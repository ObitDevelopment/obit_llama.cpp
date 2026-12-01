#include "models.h"

#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "mallard-fmt.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Obit Mallard 1.0: Qwen3.5's hybrid with compressed full-attention layers.
//
// Per full-attention layer, with h the attn_norm output and G kv groups (H/G query heads each):
//
//   s_g      = rsqrt(mean((W_k,g h)^2) + eps)                    the k_norm scalar of the frozen dense k_proj (attn_k)
//   w        = 1 + k_norm                                        [hd]        (attn_k_norm, 1 + w baked in)
//   c        = W_dkv h                                           [r]         the latent, shared by K^nope and V
//   k^R_g    = RoPE(s_g * w[:rot] * W_kr,g h)                    [G, rot]    one rope key per group (R4)
//   K^nope_g = s_g * w[rot:] * W_uk,g c                          [nope]      (attn_k_b)
//   V_g      = W_uv,g c                                          [hd]        (attn_v_b)
//
// The cache holds c and k^R (one q4_1 row per token), s (fp32) and the roped indexer key (q8_0; FORMAT.md's FP8 E4M3
// emulated with LLAMA_MALLARD_IX_CACHE=fp8emu). The read is the
// absorbed one: per head h of group g,
//
//   q~_h     = W_uk,g^T (w[rot:] * q^nope_h)                     [r]
//   score    = (s_g q~_h . c + q^R_h . k^R_g) / sqrt(hd)
//   o_h      = W_uv,g (softmax(score + mask) . c)
//
// masked to the DSA indexer's top-k keys per query: I(t, s) = sum_j w_I ReLU(q_I,j(t) . k_I(s)), one key set shared
// by all heads, ties at the k-th value broken toward the lowest key index; queries with t + 1 <= k (or any query when
// n_kv <= k) read every causal key. FORMAT.md in the Mallard release is the authoritative description.

void llama_model_mallard::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);

    ml.get_key_or_arr(LLM_KV_ATTENTION_KV_LORA_RANK, hparams.n_lora_kv_arr, hparams.n_layer_all, true);

    hparams.n_rope_groups = hparams.n_head_kv();
    ml.get_key(LLM_KV_ATTENTION_ROPE_GROUP_COUNT, hparams.n_rope_groups, false);

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

    hparams.indexer_n_rot = hparams.n_rot();
    ml.get_key(LLM_KV_ATTENTION_INDEXER_ROPE_DIMENSION_COUNT, hparams.indexer_n_rot, false);

    // the constant indexer head weight: a positive common factor of every score, so top-k does not depend on it
    float head_weight = 1.0f / std::max<uint32_t>(1, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_WEIGHT, head_weight, false);
    if (!(head_weight > 0.0f)) {
        throw std::runtime_error("mallard: the indexer head weight must be positive");
    }

    if (hparams.n_rope_groups != hparams.n_head_kv()) {
        throw std::runtime_error("mallard: only R4 rope keys (one per kv group) are supported");
    }
    if (hparams.indexer_n_rot > hparams.indexer_head_size || hparams.indexer_n_rot % 2 != 0) {
        throw std::runtime_error("mallard: bad indexer rope dimension count");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_recr(il) && hparams.n_lora_kv_arr[il] == 0) {
            throw std::runtime_error(format("mallard: full-attention layer %u has no kv_lora_rank", il));
        }
    }
    if (hparams.n_layer_nextn > 0) {
        throw std::runtime_error("mallard: MTP layers are not supported");
    }
}

void llama_model_mallard::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;
    GGML_UNUSED(ml);

    const int64_t hd    = hparams.n_embd_head_k();
    const int64_t G     = hparams.n_rope_groups;
    const int64_t rot   = hparams.n_rot();
    const int64_t nope  = hd - rot;
    const int64_t n_idx = hparams.indexer_n_head;
    const int64_t d_idx = hparams.indexer_head_size;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t head_v_dim = hparams.ssm_d_state;
    const int64_t n_k_heads  = hparams.ssm_n_group;
    const int64_t n_v_heads  = hparams.ssm_dt_rank;
    const int64_t key_dim    = head_k_dim * n_k_heads;
    const int64_t value_dim  = head_v_dim * n_v_heads;
    const int64_t conv_dim   = key_dim * 2 + value_dim;

    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, 0);

        if (!hparams.is_recr(il)) {
            const int64_t r = hparams.n_lora_kv_arr[il];

            // query + output gate, q_norm (1 + w baked in by the converter), output
            layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", il), { n_embd, hd * n_head * 2 }, 0);
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { hd }, 0);
            layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { hd * n_head, n_embd }, 0);

            // frozen dense k_proj: only its per-group RMS scalars s_g are used; k_norm (1 + w baked in)
            layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", il), { n_embd, hd * G }, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { hd }, 0);

            // [ W_dkv (r) | W_kr (G x rot) ]
            layer.wkv_a_mqa   = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", il), { n_embd, r + G * rot }, 0);
            // W_uk per group {nope, r, G} (stored transposed), W_uv per group {r, hd, G}
            layer.wk_b        = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", il), { nope, r, G }, 0);
            layer.wv_b        = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", il), { r, hd, G }, 0);

            // DSA lightning indexer (head weights are a constant unless a learned projection is shipped)
            layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", il), { n_embd, n_idx * d_idx }, 0);
            layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", il), { n_embd, d_idx }, 0);
            layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", il), { n_embd, n_idx }, TENSOR_NOT_REQUIRED);
        } else {
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, 0);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, 0);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, 0);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, 0);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, 0);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, 0);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, 0);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_mallard::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

namespace {

// slot indices of the current ubatch in the indexer key cache (it mirrors the attention cache cell for cell)
class llm_graph_input_mallard_idx : public llm_graph_input_i {
public:
    explicit llm_graph_input_mallard_idx(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_mallard_idx() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        return mctx->get_idx() != nullptr && k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    ggml_tensor * k_idxs = nullptr; // I64 [n_tokens]

    const llama_memory_hybrid_idx_context * mctx;
};

} // namespace

llama_model_mallard::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llama_model_qwen35::graph(model, params, nullptr) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    // mallard always builds llama_memory_hybrid_idx (llama_model::create_memory)
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);
    GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
            "the indexer cache must track the attention cache cell for cell");

    ggml_tensor * k_idxs_idx = nullptr;
    {
        auto inp_idx = std::make_unique<llm_graph_input_mallard_idx>(mctx_hyb);
        inp_idx->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        k_idxs_idx = inp_idx->k_idxs;
        res->add_input(std::move(inp_idx));
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn_mla(inp->get_attn(), mctx_idx, k_idxs_idx, cur, inp_pos, il);
        }

        // a separate MTP draft (qwen35 mtp-*.gguf, --spec-type draft-mtp) reads h_nextn: keep every row until the
        // output norm unless the context asked for the masked rows only (as llama_model_qwen35::graph does)
        if (il == n_layer - 1 && inp_out_ids && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        ggml_tensor * ffn_residual = cur;

        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// dequantize / upcast a (possibly non-contiguous) cache view for an exact fp32 read
static ggml_tensor * mallard_f32(ggml_context * ctx, ggml_tensor * t) {
    if (t->type == GGML_TYPE_F32) {
        return t;
    }
    return ggml_cast(ctx, t, GGML_TYPE_F32);
}

bool llama_mallard_ix_fp8emu() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_MALLARD_IX_CACHE");
        if (!v || !*v) {
            return false;
        }
        if (strcmp(v, "fp8emu") != 0) {
            throw std::runtime_error(std::string("mallard: unknown LLAMA_MALLARD_IX_CACHE '") + v + "' (fp8emu)");
        }
        return true;
    }();
    return on;
}

// The reference rounds its activations to the model dtype (h.dtype: bf16 for the release, fp32 for an fp32 checkpoint)
// at fixed points before the cache quantisers (FORMAT.md 4.3 / 4.6): c, k_pre, k_rope, k_I and q_I are bf16 tensors
// there. A 4-bit cache turns any input difference into whole-step code flips, so the port rounds at the same points.
// LLAMA_MALLARD_ACT_BF16=0/1 forces it; by default it is on unless the layer's weights are F32 / F16 (the fp32 tiny
// parity models, whose reference runs in fp32).
static bool mallard_act_bf16(const ggml_tensor * w) {
    static const int env = [] {
        const char * v = getenv("LLAMA_MALLARD_ACT_BF16");
        return v && *v ? atoi(v) : -1;
    }();
    if (env >= 0) {
        return env != 0;
    }
    return w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16;
}

// Decode gather (FORMAT.md 4.7, the release's `_decode_b`): a ubatch of at most MALLARD_GATHER_MAX_TOKENS query rows
// above k gathers each row's selected latent rows [c | k^R] and s scalars with get_rows and runs the absorbed read
// over those k keys only, instead of dequantising the whole latent and masking. Same selection and math as the
// whole-cache read (logits equal up to fp reordering). LLAMA_MALLARD_DECODE_GATHER=0 keeps the whole-cache read.
static constexpr int64_t MALLARD_GATHER_MAX_TOKENS = 8;

// Prefill gather: ubatches of more than MALLARD_GATHER_MAX_TOKENS rows (one sequence, n_kv > k) run the same gathered
// read in blocks of LLAMA_MALLARD_PREFILL_BLOCK query rows (default 8): per block, the indexer scores, the top-k, the
// k selected latent rows per row and the absorbed read over them. Transient memory is O(block x k), not O(ubatch x n_kv)
// as in the whole-cache read (fp32 scores for every cached key: ~8 GiB at 262k for the 27B), and each query reads k keys
// instead of n_kv. LLAMA_MALLARD_PREFILL_GATHER=0 keeps the whole-cache read for prefill.
static bool mallard_prefill_gather() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_MALLARD_PREFILL_GATHER");
        return !(v && *v && atoi(v) == 0);
    }();
    return on;
}

int64_t llama_mallard_prefill_block() {
    static const int64_t b = [] {
        const char * v = getenv("LLAMA_MALLARD_PREFILL_BLOCK");
        const int64_t n = (v && *v) ? atoll(v) : 8;
        return n > 0 ? n : 8;
    }();
    return b;
}

// transient budget of the dense (whole-cache, row-blocked) prefill read; LLAMA_MALLARD_PREFILL_DENSE_MB=0 always gathers
static int64_t llama_mallard_prefill_dense_bytes() {
    static const int64_t b = [] {
        const char * v = getenv("LLAMA_MALLARD_PREFILL_DENSE_MB");
        const int64_t n = (v && *v) ? atoll(v) : 256;
        return (n > 0 ? n : 0) * 1024 * 1024;
    }();
    return b;
}

static bool mallard_decode_gather() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_MALLARD_DECODE_GATHER");
        return !(v && *v && atoi(v) == 0);
    }();
    return on;
}

// Fused decode kernels (on by default; each switch keeps the stock-op path of the decode gather for comparison):
// LLAMA_MALLARD_FUSED_INDEXER=0  the indexer score + top-k as stock ops (whole-cache f32 cast, mul_mat, ggml_top_k)
//                                instead of ggml_mallard_indexer_topk, which reads the key cache in place;
// LLAMA_MALLARD_FUSED_ATTN=0     the gathered read as get_rows + mul_mat + soft_max instead of ggml_mallard_sparse_attn.
static bool mallard_env_on(const char * name) {
    const char * v = getenv(name);
    return !(v && *v && atoi(v) == 0);
}

static bool mallard_fused_indexer() {
    static const bool on = mallard_env_on("LLAMA_MALLARD_FUSED_INDEXER");
    return on;
}

static bool mallard_fused_attn() {
    static const bool on = mallard_env_on("LLAMA_MALLARD_FUSED_ATTN");
    return on;
}

// Fused prefill: ubatches of more than MALLARD_GATHER_MAX_TOKENS rows (one sequence, n_kv > k) run the decode ops over
// all of their rows at once (ggml_mallard_indexer_topk + ggml_mallard_sparse_attn; on CUDA both have prompt-sized
// kernels) instead of the blocked prefill below. LLAMA_MALLARD_FUSED_PREFILL=0 keeps the blocked prefill.
static bool mallard_fused_prefill() {
    static const bool on = mallard_env_on("LLAMA_MALLARD_FUSED_PREFILL");
    return on;
}

// A fused op is used only if the device holding the cache it reads supports it (on CUDA: sm_70+ for the indexer,
// sm_80+ for the read, within the device's shared memory). Elsewhere the stock ops run instead of the op moving to the
// CPU.
static bool mallard_cache_dev_supports(const ggml_tensor * cache, const ggml_tensor * op) {
    const ggml_tensor * t = cache->view_src ? cache->view_src : cache;
    if (t->buffer == nullptr) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    return dev == nullptr || ggml_backend_dev_supports_op(dev, op);
}

ggml_tensor * llama_model_mallard::graph::build_layer_attn_mla(
        llm_graph_input_attn_kv      * inp_attn,
        const llama_kv_cache_context * mctx_idx,
        ggml_tensor                  * k_idxs_idx,
        ggml_tensor                  * cur,
        ggml_tensor                  * inp_pos,
        int                            il) {
    const auto & layer = model.layers[il];

    const int64_t hd    = hparams.n_embd_head_k();
    const int64_t H     = n_head;
    const int64_t G     = hparams.n_rope_groups;
    const int64_t rot   = n_rot;
    const int64_t nope  = hd - rot;
    const int64_t r     = hparams.n_lora_kv_arr[il];
    const int64_t n_idx = hparams.indexer_n_head;
    const int64_t d_idx = hparams.indexer_head_size;
    const int64_t r_idx = hparams.indexer_n_rot;
    const float   eps   = hparams.f_norm_rms_eps;

    GGML_ASSERT(H % G == 0);
    const int64_t rep = H / G;

    const auto * mctx_attn = inp_attn->mctx;

    const bool act_bf16 = mallard_act_bf16(layer.wkv_a_mqa);
    auto rnd = [&](ggml_tensor * t) { return act_bf16 ? mallard_bf16(ctx0, t) : t; };

    // ---------------------------------------------------------------- query side (Qwen3.5's, verbatim)
    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s); // [2*hd*H, n_tokens]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * q = ggml_view_3d(ctx0, Qcur_full, hd, H, n_tokens,
            ggml_element_size(Qcur_full) * hd * 2,
            ggml_element_size(Qcur_full) * hd * 2 * H, 0);
    q = build_norm(q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(q, "Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, hd, H, n_tokens,
            ggml_element_size(Qcur_full) * hd * 2,
            ggml_element_size(Qcur_full) * hd * 2 * H,
            ggml_element_size(Qcur_full) * hd);
    gate = ggml_cont_2d(ctx0, gate, hd * H, n_tokens);
    cb(gate, "gate_reshaped", il);

    // partial RoPE on the first rot dims (HF rotate_half = NEOX)
    q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, rot, LLAMA_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "Qcur", il); // [hd, H, n_tokens], contiguous

    // ---------------------------------------------------------------- key side: what this ubatch writes
    ggml_tensor * kva = build_lora_mm(layer.wkv_a_mqa, cur); // [r + G*rot, n_tokens]
    cb(kva, "kv_a", il);

    ggml_tensor * c_cur = ggml_view_2d(ctx0, kva, r, n_tokens, kva->nb[1], 0);
    ggml_tensor * kr    = ggml_view_3d(ctx0, kva, rot, G, n_tokens,
            ggml_row_size(kva->type, rot), kva->nb[1], ggml_row_size(kva->type, r));

    // s_g = rsqrt(mean((W_k,g h)^2) + eps) from the frozen dense k_proj
    ggml_tensor * kd = rnd(build_lora_mm(layer.wk, cur, layer.wk_s));                        // k_pre (bf16)
    kd = ggml_reshape_3d(ctx0, kd, hd, G, n_tokens);
    ggml_tensor * s_cur = ggml_mean(ctx0, ggml_sqr(ctx0, kd));                  // [1, G, n_tokens]
    s_cur = ggml_exp(ctx0, ggml_scale(ctx0, ggml_log(ctx0, ggml_scale_bias(ctx0, s_cur, 1.0f, eps)), -0.5f));
    cb(s_cur, "k_norm_scale", il);

    ggml_tensor * kn_rope = ggml_view_1d(ctx0, layer.attn_k_norm, rot,  0);
    ggml_tensor * kn_nope = ggml_view_1d(ctx0, layer.attn_k_norm, nope, ggml_row_size(layer.attn_k_norm->type, rot));

    kr = ggml_mul(ctx0, ggml_mul(ctx0, kr, s_cur), kn_rope);                    // [rot, G, n_tokens] (kr s) w, as the ref
    kr = ggml_rope_ext(ctx0, kr, inp_pos, nullptr, rot, LLAMA_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    kr = rnd(kr);                                                               // k_rope (bf16)
    cb(kr, "k_rope", il);

    // cache row: [ c | k^R ]
    c_cur = act_bf16 ? mallard_bf16(ctx0, c_cur) : ggml_cont(ctx0, c_cur);    // c (bf16)
    ggml_tensor * k_row = ggml_concat(ctx0, c_cur, ggml_reshape_2d(ctx0, kr, rot * G, n_tokens), 0);
    k_row = ggml_reshape_3d(ctx0, k_row, r + rot * G, 1, n_tokens);
    cb(k_row, "k_row", il);

    ggml_build_forward_expand(gf, mctx_attn->cpy_k(ctx0, k_row, inp_attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_attn->cpy_v(ctx0, ggml_reshape_3d(ctx0, s_cur, G, 1, n_tokens), inp_attn->get_v_idxs(), il));

    // ---------------------------------------------------------------- the lightning indexer: write its key
    ggml_tensor * qi = rnd(build_lora_mm(layer.indexer_attn_q_b, cur));
    qi = ggml_reshape_3d(ctx0, qi, d_idx, n_idx, n_tokens);
    qi = ggml_rope_ext(ctx0, qi, inp_pos, nullptr, r_idx, LLAMA_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    qi = rnd(qi);                                                               // q_I (bf16)
    cb(qi, "indexer_q", il);

    ggml_tensor * ki = rnd(build_lora_mm(layer.indexer_attn_k, cur));
    ki = ggml_reshape_3d(ctx0, ki, d_idx, 1, n_tokens);
    ki = ggml_rope_ext(ctx0, ki, inp_pos, nullptr, r_idx, LLAMA_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    ki = rnd(ki);                                                               // k_I (bf16)
    if (llama_mallard_ix_fp8emu()) {
        cb(ki, "indexer_k_in", il);
        ki = mallard_fp8emu(ctx0, ki);
    }
    cb(ki, "indexer_k", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ki, k_idxs_idx, il));

    // ---------------------------------------------------------------- read the cache
    ggml_tensor * k_all = mctx_attn->get_k(ctx0, il); // [r + G*rot, 1, n_kv, ns]
    ggml_tensor * s_all = mctx_attn->get_v(ctx0, il); // [G, 1, n_kv, ns]

    const int64_t n_kv = k_all->ne[2];
    const int64_t ns   = k_all->ne[3];

    GGML_ASSERT(n_tokens % ns == 0);
    const int64_t n_tps = n_tokens / ns;

    ggml_tensor * kq_mask = inp_attn->get_kq_mask(); // [n_kv, n_tps, 1, ns]

    const float kq_scale_mla = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(hd)) : hparams.f_attention_scale;

    if (n_kv > (int64_t) hparams.indexer_top_k && ns == 1 && n_tps > MALLARD_GATHER_MAX_TOKENS && mallard_fused_prefill() &&
            !layer.indexer_proj && k_all->type == GGML_TYPE_Q4_1 && s_all->type == GGML_TYPE_F32) {
        // ------------------------------------------------------------ fused prefill: every row of the ubatch at once
        const int64_t k = hparams.indexer_top_k;

        ggml_tensor * ki_all = mctx_idx->get_k(ctx0, il); // [d_idx, 1, n_kv, 1]
        const ggml_type ix_type = ki_all->type;
        if (ix_type == GGML_TYPE_Q8_0 || ix_type == GGML_TYPE_F32 || ix_type == GGML_TYPE_F16) {
            ggml_tensor * qi4   = ggml_view_4d(ctx0, qi, d_idx, n_idx, n_tps, 1, qi->nb[1], qi->nb[2], qi->nb[2]*n_tps, 0);
            ggml_tensor * top_k = ggml_mallard_indexer_topk(ctx0, qi4, ki_all, kq_mask, (int) k);   // [k, n_tps, 1, 1]

            // q~ = W_uk,g^T (w[rot:] q^nope)   [r, n_tps, H]
            ggml_tensor * q_nope = ggml_view_3d(ctx0, q, nope, H, n_tokens, q->nb[1], q->nb[2], ggml_row_size(q->type, rot));
            q_nope = ggml_mul(ctx0, q_nope, kn_nope);
            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);                                      // [nope, n_tps, H]
            ggml_tensor * q_lat = ggml_mul_mat(ctx0, layer.wk_b, q_nope);

            ggml_tensor * q_rope   = ggml_view_3d(ctx0, q, rot, n_tps, H, q->nb[2], q->nb[1], 0);   // [rot, n_tps, H]
            const int64_t n_row    = k_all->ne[0];                                                  // r + G*rot
            ggml_tensor * rows_all = ggml_view_2d(ctx0, k_all, n_row, n_kv, k_all->nb[2], 0);       // [r + G*rot, n_kv]
            ggml_tensor * s2       = ggml_view_2d(ctx0, s_all, G,     n_kv, s_all->nb[2], 0);       // [G, n_kv]
            ggml_tensor * top_k_2  = ggml_view_2d(ctx0, top_k, k, n_tps, top_k->nb[1], 0);
            // the mask itself, not a view of it: the scheduler copies a host input to the device once per source
            // tensor, so a per-layer view would cost one n_kv x n_tps copy per layer (and its transfer per ubatch)
            ggml_tensor * o_lat    = ggml_mallard_sparse_attn(ctx0, q_lat, q_rope, rows_all, s2, top_k_2, kq_mask, kq_scale_mla);

            if (mallard_cache_dev_supports(ki_all, top_k) && mallard_cache_dev_supports(k_all, o_lat)) {
                cb(top_k, "top_k", il);
                cb(q_lat, "q_lat", il);
                cb(o_lat, "o_lat", il);                                                         // [r, n_tps, H]

                ggml_tensor * o = ggml_mul_mat(ctx0, layer.wv_b, o_lat);
                o = ggml_permute(ctx0, o, 0, 2, 1, 3);                    // [hd, H, n_tps]
                o = ggml_cont_2d(ctx0, o, hd * H, n_tokens);
                cb(o, "attn_pregate", il);

                o = ggml_mul(ctx0, o, ggml_sigmoid(ctx0, gate));
                cb(o, "attn_gated", il);

                o = build_lora_mm(layer.wo, o, layer.wo_s);
                cb(o, "attn_output", il);
                return o;
            }
        }
    }

    if (n_kv > (int64_t) hparams.indexer_top_k && ns == 1 && n_tps > MALLARD_GATHER_MAX_TOKENS &&
            mallard_decode_gather() && mallard_prefill_gather()) {
        // ------------------------------------------------------------ prefill in blocks of query rows
        // Per block: the indexer and top-k exactly as below (same ops, same tie rule), then one of two reads:
        //   dense:  the whole-cache read below, restricted to the block's rows. Its transient is n_kv x rows x heads,
        //           so the block is sized to a fixed budget; used while that still leaves >= 16 rows per block.
        //   gather: the decode gather's read batched over the block's rows (k selected latent rows per query). Its
        //           cost does not grow with n_kv, but it moves k x r floats per query row, so it only wins at long
        //           context.
        // Nothing here is O(n_tps x n_kv) except the input mask itself.
        const int64_t k    = hparams.indexer_top_k;
        const float   kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(hd)) : hparams.f_attention_scale;

        const int64_t b_dense = llama_mallard_prefill_dense_bytes() / (n_kv * 16 * H);   // ~4 live f32 [n_kv, rows, H]
        const bool    dense   = b_dense >= std::min<int64_t>(n_tps, 16);
        const int64_t B       = dense ? std::min<int64_t>(b_dense, n_tps) : llama_mallard_prefill_block();

        ggml_tensor * c_all = nullptr, * kr_all = nullptr, * c_t_all = nullptr, * s_h = nullptr;
        if (dense) {
            c_all   = mallard_f32(ctx0, ggml_view_2d(ctx0, k_all, r, n_kv, k_all->nb[2], 0));            // [r, n_kv]
            kr_all  = mallard_f32(ctx0, ggml_view_3d(ctx0, k_all, rot, n_kv, G,
                    k_all->nb[2], ggml_row_size(k_all->type, rot), ggml_row_size(k_all->type, r)));        // [rot, n_kv, G]
            c_t_all = ggml_cont(ctx0, ggml_transpose(ctx0, c_all));                                        // [n_kv, r]
            ggml_tensor * sf = ggml_reshape_4d(ctx0, ggml_cont(ctx0, mallard_f32(ctx0, s_all)), 1, G, n_kv, 1);
            sf  = ggml_repeat_4d(ctx0, sf, rep, G, n_kv, 1);                                               // h = g*rep + j
            sf  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, sf, H, n_kv)));               // [n_kv, H]
            s_h = ggml_reshape_3d(ctx0, sf, n_kv, 1, H);                                                   // [n_kv, 1, H]
        }

        ggml_tensor * ki_all = mctx_idx->get_k(ctx0, il); // [d_idx, 1, n_kv, 1]
        ki_all = ggml_view_2d(ctx0, ki_all, d_idx, n_kv, ki_all->nb[2], 0);
        ki_all = mallard_f32(ctx0, ki_all);                // [d_idx, n_kv]

        ggml_tensor * wi = nullptr;
        if (layer.indexer_proj) {
            wi = build_lora_mm(layer.indexer_proj, cur);   // [n_idx, n_tokens]
            cb(wi, "indexer_weights", il);
        }
        ggml_tensor * idx1 = layer.indexer_proj ? nullptr : ggml_arange(ctx0, 1.0f, (float) n_kv + 1.0f, 1.0f);

        // q^nope -> latent for every row once: q~ = W_uk,g^T (w[rot:] q^nope)   [r, n_tps, H]
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, nope, H, n_tokens, q->nb[1], q->nb[2], ggml_row_size(q->type, rot));
        q_nope = ggml_mul(ctx0, q_nope, kn_nope);
        q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3); // [nope, n_tps, H]
        ggml_tensor * q_lat = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
        cb(q_lat, "q_lat", il);

        // packed cache rows [ c | k^R ]: the two parts as row views (get_rows reads ne0 elements at each row's start)
        ggml_tensor * c_rows  = ggml_view_2d(ctx0, k_all, r,       n_kv, k_all->nb[2], 0);
        ggml_tensor * kr_rows = ggml_view_2d(ctx0, k_all, G * rot, n_kv, k_all->nb[2], ggml_row_size(k_all->type, r));
        ggml_tensor * s2      = ggml_view_2d(ctx0, s_all, G,       n_kv, s_all->nb[2], 0);   // [G, n_kv]

        // o_lat = the blocks' outputs concatenated along the rows, merged pairwise as they come (O(n log n) copies)
        std::vector<std::pair<ggml_tensor *, int64_t>> parts;
        auto push_part = [&](ggml_tensor * t) {
            parts.push_back({t, 1});
            while (parts.size() >= 2 && parts[parts.size() - 2].second == parts.back().second) {
                auto b = parts.back(); parts.pop_back();
                auto & a = parts.back();
                a = {ggml_concat(ctx0, a.first, b.first, 1), a.second + b.second};
            }
        };

        for (int64_t t0 = 0; t0 < n_tps; t0 += B) {
            const int64_t nb = std::min(B, n_tps - t0);

            // mask rows of this block, f32
            ggml_tensor * m_b = ggml_view_2d(ctx0, kq_mask, n_kv, nb, kq_mask->nb[1], t0*kq_mask->nb[1]);
            m_b = ggml_cast(ctx0, m_b, GGML_TYPE_F32);                                       // [n_kv, nb]

            // indexer scores I(t, s) = sum_j w_j ReLU(q_I,j(t) . k_I(s))
            ggml_tensor * qi_b = ggml_view_3d(ctx0, qi, d_idx, n_idx, nb, qi->nb[1], qi->nb[2], t0*qi->nb[2]);
            ggml_tensor * isc  = ggml_mul_mat(ctx0, ki_all, qi_b);                            // [n_kv, n_idx, nb]
            ggml_mul_mat_set_prec(isc, GGML_PREC_F32);
            isc = ggml_relu(ctx0, isc);
            if (wi) {
                ggml_tensor * wi_b = ggml_view_3d(ctx0, wi, 1, n_idx, nb, wi->nb[0], wi->nb[1], t0*wi->nb[1]);
                isc = ggml_mul(ctx0, isc, wi_b);
            }
            ggml_tensor * score = nullptr;
            for (int64_t j = 0; j < n_idx; ++j) {
                ggml_tensor * sj = ggml_view_3d(ctx0, isc, n_kv, 1, nb, isc->nb[1], isc->nb[2], j*isc->nb[1]);
                score = score ? ggml_add(ctx0, score, sj) : sj;
            }
            score = ggml_reshape_2d(ctx0, ggml_cont(ctx0, score), n_kv, nb);
            if (idx1) {
                ggml_tensor * zero = ggml_scale_bias(ctx0, ggml_step(ctx0, score), -1.0f, 1.0f);
                score = ggml_sub(ctx0, score, ggml_mul(ctx0, zero, idx1));
            }
            score = ggml_add(ctx0, score, m_b);
            cb(score, "indexer_score", il);

            ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, k));               // [k, nb] key cells
            cb(top_k, "top_k", il);
            if (dense) {
                // the whole-cache read below on this block's rows: unmask the selected keys, re-apply the causal mask
                ggml_tensor * mask_all = ggml_reshape_3d(ctx0, ggml_fill(ctx0, m_b, -INFINITY), 1, n_kv, nb);
                ggml_tensor * zeros    = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, k, nb), 0.0f);
                ggml_tensor * sel      = ggml_set_rows(ctx0, mask_all, zeros, top_k);              // [1, n_kv, nb]
                ggml_tensor * m_sel    = ggml_add(ctx0, ggml_reshape_2d(ctx0, sel, n_kv, nb), m_b); // [n_kv, nb]
                cb(m_sel, "kq_mask_top_k", il);

                ggml_tensor * q_lat_b  = ggml_cont(ctx0, ggml_view_3d(ctx0, q_lat, r, nb, H,
                        q_lat->nb[1], q_lat->nb[2], t0*q_lat->nb[1]));                             // [r, nb, H]
                ggml_tensor * q_rope_b = ggml_cont(ctx0, ggml_permute(ctx0, ggml_view_3d(ctx0, q, rot, H, nb,
                        q->nb[1], q->nb[2], t0*q->nb[2]), 0, 2, 1, 3));                            // [rot, nb, H]

                // rows x heads in the GEMMs' N dimension: one pass over the cache per block, not one per head
                ggml_tensor * kq = ggml_mul_mat(ctx0, c_all, ggml_reshape_2d(ctx0, q_lat_b, r, nb*H));
                ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
                kq = ggml_mul(ctx0, ggml_reshape_3d(ctx0, kq, n_kv, nb, H), s_h);                  // [n_kv, nb, H]
                ggml_tensor * kq_rope = ggml_mul_mat(ctx0, kr_all, ggml_reshape_3d(ctx0, q_rope_b, rot, nb*rep, G));
                ggml_mul_mat_set_prec(kq_rope, GGML_PREC_F32);                                     // [n_kv, nb*rep, G]
                kq = ggml_add(ctx0, kq, ggml_reshape_3d(ctx0, kq_rope, n_kv, nb, H));
                cb(kq, "kq", il);

                kq = ggml_soft_max_ext(ctx0, kq, m_sel, kq_scale, 0.0f);
                cb(kq, "kq_soft_max", il);

                ggml_tensor * o_b = ggml_mul_mat(ctx0, c_t_all, ggml_reshape_2d(ctx0, kq, n_kv, nb*H));
                push_part(ggml_reshape_3d(ctx0, o_b, r, nb, H));                                    // [r, nb, H]
                continue;
            }

            ggml_tensor * idx = ggml_reshape_1d(ctx0, top_k, k*nb);

            // gather the selected rows of every query in the block
            ggml_tensor * c_g  = ggml_get_rows(ctx0, c_rows,  idx);                           // [r, k*nb] f32
            ggml_tensor * kr_g = ggml_get_rows(ctx0, kr_rows, idx);                           // [G*rot, k*nb] f32
            cb(c_g, "latent_gathered", il);
            c_g  = ggml_reshape_3d(ctx0, c_g, r, k, nb);
            kr_g = ggml_reshape_4d(ctx0, kr_g, rot, G, k, nb);
            kr_g = ggml_cont(ctx0, ggml_permute(ctx0, kr_g, 0, 2, 1, 3));                    // [rot, k, G, nb]

            // queries of the block with the heads in the GEMM's N dimension (one [k x H] GEMM per query row, not
            // H matrix-vector products): q~ [r, H, nb]; q^R [rot, rep, G, nb] (head h = g*rep + j)
            ggml_tensor * q_lat_b = ggml_cont(ctx0, ggml_view_3d(ctx0, q_lat, r, H, nb,
                    q_lat->nb[2], q_lat->nb[1], t0*q_lat->nb[1]));                           // [r, H, nb]
            ggml_tensor * q_rope_b = ggml_cont(ctx0, ggml_view_4d(ctx0, q, rot, rep, G, nb,
                    q->nb[1], q->nb[1]*rep, q->nb[2], t0*q->nb[2]));                         // [rot, rep, G, nb]

            ggml_tensor * kq = ggml_mul_mat(ctx0, c_g, q_lat_b);                              // [k, H, nb]
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

            // s_g of each selected key, per head: [k, H, nb]
            ggml_tensor * sg = ggml_get_rows(ctx0, s2, idx);                                  // [G, k*nb]
            sg = ggml_reshape_3d(ctx0, sg, 1, G, k*nb);
            sg = ggml_repeat_4d(ctx0, sg, rep, G, k*nb, 1);                                   // [rep, G, k*nb]
            sg = ggml_reshape_2d(ctx0, sg, H, k*nb);
            sg = ggml_cont(ctx0, ggml_transpose(ctx0, sg));                                    // [k*nb, H]
            sg = ggml_reshape_3d(ctx0, sg, k, nb, H);
            sg = ggml_cont(ctx0, ggml_permute(ctx0, sg, 0, 2, 1, 3));                         // [k, H, nb]
            kq = ggml_mul(ctx0, kq, sg);

            ggml_tensor * kq_rope = ggml_mul_mat(ctx0, kr_g, q_rope_b);                       // [k, rep, G, nb]
            ggml_mul_mat_set_prec(kq_rope, GGML_PREC_F32);
            kq = ggml_add(ctx0, kq, ggml_reshape_3d(ctx0, kq_rope, k, H, nb));
            cb(kq, "kq", il);

            // the causal mask at the selected cells
            ggml_tensor * m_g = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, m_b, 1, n_kv, nb), top_k); // [1, k, nb]
            m_g = ggml_reshape_4d(ctx0, m_g, k, 1, 1, nb);

            // softmax per (row, head): the mask is per row, broadcast over the heads in dim 2
            kq = ggml_reshape_4d(ctx0, kq, k, 1, H, nb);
            kq = ggml_soft_max_ext(ctx0, kq, m_g, kq_scale, 0.0f);
            kq = ggml_reshape_3d(ctx0, kq, k, H, nb);
            cb(kq, "kq_soft_max", il);

            // o = c_g^T P as an outer-product GEMM over the k selected rows: no transposed copy of the gathered rows
            ggml_tensor * o_b = ggml_out_prod(ctx0, c_g, ggml_cont(ctx0, ggml_transpose(ctx0, kq)));    // [r, H, nb]
            push_part(ggml_cont(ctx0, ggml_permute(ctx0, o_b, 0, 2, 1, 3)));                 // [r, nb, H]
        }
        while (parts.size() > 1) {
            auto b = parts.back(); parts.pop_back();
            parts.back().first = ggml_concat(ctx0, parts.back().first, b.first, 1);
        }
        ggml_tensor * o_lat = parts[0].first;
        cb(o_lat, "o_lat", il);                                                               // [r, n_tps, H]

        ggml_tensor * o = ggml_mul_mat(ctx0, layer.wv_b, o_lat);
        o = ggml_permute(ctx0, o, 0, 2, 1, 3);                    // [hd, H, n_tps]
        o = ggml_cont_2d(ctx0, o, hd * H, n_tokens);
        cb(o, "attn_pregate", il);

        o = ggml_mul(ctx0, o, ggml_sigmoid(ctx0, gate));
        cb(o, "attn_gated", il);

        o = build_lora_mm(layer.wo, o, layer.wo_s);
        cb(o, "attn_output", il);
        return o;
    }

    if (kq_mask->type != GGML_TYPE_F32) {
        kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
    }

    const int64_t n_top_k = hparams.indexer_top_k;
    const bool    sparse  = n_kv > n_top_k;
    const bool    gather  = sparse && ns == 1 && n_tps <= MALLARD_GATHER_MAX_TOKENS && mallard_decode_gather();

    // ---------------------------------------------------------------- top-k selection
    // with n_kv <= top_k every query reads every causal key: the mask is the causal one
    ggml_tensor * kq_mask_sel = kq_mask;
    ggml_tensor * top_k       = nullptr;

    const ggml_type ix_type  = sparse ? mctx_idx->get_k(ctx0, il)->type : GGML_TYPE_COUNT;
    const bool      fused_ix = gather && !layer.indexer_proj && mallard_fused_indexer() &&
            (ix_type == GGML_TYPE_Q8_0 || ix_type == GGML_TYPE_F32 || ix_type == GGML_TYPE_F16);

    if (fused_ix) {
        // the scores, the ReLU-zero tie rule and the top-k in one op over the cache as stored: the same set as the
        // stock-op path below up to fp32 summation order (its ties go to the lowest cell too), in cell order
        ggml_tensor * ki_all = mctx_idx->get_k(ctx0, il); // [d_idx, 1, n_kv, 1]
        ggml_tensor * qi4 = ggml_view_4d(ctx0, qi, d_idx, n_idx, n_tps, ns, qi->nb[1], qi->nb[2], qi->nb[2]*n_tps, 0);
        ggml_tensor * t = ggml_mallard_indexer_topk(ctx0, qi4, ki_all, kq_mask, (int) n_top_k); // [n_top_k, n_tps, 1, 1]
        if (mallard_cache_dev_supports(ki_all, t)) {
            top_k = t;
        }
    }

    if (top_k != nullptr) {
        cb(top_k, "top_k", il);
    } else if (sparse) {
        ggml_tensor * ki_all = mctx_idx->get_k(ctx0, il); // [d_idx, 1, n_kv, ns]
        ki_all = ggml_view_4d(ctx0, ki_all, d_idx, n_kv, 1, ns, ki_all->nb[2], ki_all->nb[3], ki_all->nb[3], 0);
        ki_all = mallard_f32(ctx0, ki_all);

        // [d_idx, n_idx, n_tps, ns]
        ggml_tensor * qi4 = ggml_view_4d(ctx0, qi, d_idx, n_idx, n_tps, ns, qi->nb[1], qi->nb[2], qi->nb[2]*n_tps, 0);

        ggml_tensor * isc = ggml_mul_mat(ctx0, ki_all, qi4); // [n_kv, n_idx, n_tps, ns]
        ggml_mul_mat_set_prec(isc, GGML_PREC_F32);
        isc = ggml_relu(ctx0, isc);

        if (layer.indexer_proj) {
            ggml_tensor * wi = build_lora_mm(layer.indexer_proj, cur); // [n_idx, n_tokens]
            wi = ggml_reshape_4d(ctx0, wi, 1, n_idx, n_tps, ns);
            cb(wi, "indexer_weights", il);
            isc = ggml_mul(ctx0, isc, wi);
        }

        // sum over the indexer heads
        ggml_tensor * score = nullptr;
        for (int64_t j = 0; j < n_idx; ++j) {
            ggml_tensor * sj = ggml_view_4d(ctx0, isc, n_kv, 1, n_tps, ns, isc->nb[1], isc->nb[2], isc->nb[3], j*isc->nb[1]);
            score = score ? ggml_add(ctx0, score, sj) : sj;
        }
        score = ggml_reshape_4d(ctx0, ggml_cont(ctx0, score), n_kv, n_tps, 1, ns);

        // ties at the k-th value go to the lowest key index. With non-negative head weights every score is >= 0 and
        // exact ties are the ReLU zeros: score 0 at key cell i becomes -(i + 1), below every positive score and
        // ordered by index. (Cell index = key index for a sequence written in order.)
        if (!layer.indexer_proj) {
            ggml_tensor * idx1 = ggml_arange(ctx0, 1.0f, (float) n_kv + 1.0f, 1.0f);        // [n_kv]
            ggml_tensor * zero = ggml_scale_bias(ctx0, ggml_step(ctx0, score), -1.0f, 1.0f); // 1 where score == 0
            score = ggml_sub(ctx0, score, ggml_mul(ctx0, zero, idx1));
        }
        score = ggml_add(ctx0, score, kq_mask);
        cb(score, "indexer_score", il);

        top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k)); // [n_top_k, n_tps, 1, ns]
        cb(top_k, "top_k", il);
    }

    if (sparse && !gather) {
        // unmask the selected keys (as llm_graph_context::build_attn for DSA), then re-apply the causal mask
        ggml_tensor * mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);
        mask_all = ggml_view_4d(ctx0, mask_all, 1, mask_all->ne[0], mask_all->ne[1], mask_all->ne[3],
                mask_all->nb[0], mask_all->nb[1], mask_all->nb[2], 0);

        ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
                top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

        ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
        zeros = ggml_fill(ctx0, zeros, 0.0f);

        ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, top_k_3d);
        sel = ggml_view_4d(ctx0, sel, sel->ne[1], sel->ne[2], 1, sel->ne[3], sel->nb[2], sel->nb[3], sel->nb[3], 0);

        kq_mask_sel = ggml_add(ctx0, sel, kq_mask);
        cb(kq_mask_sel, "kq_mask_top_k", il);
    }

    // ---------------------------------------------------------------- absorbed latent attention
    // q^nope_h -> latent: q~ = W_uk,g^T q^nope   [r, n_tps, H, ns] (group g = h / rep: mul_mat broadcast)
    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, nope, H, n_tokens, q->nb[1], q->nb[2], ggml_row_size(q->type, rot));
    q_nope = ggml_mul(ctx0, q_nope, kn_nope);                                      // w[rot:] * q^nope
    q_nope = ggml_reshape_4d(ctx0, q_nope, nope, H, n_tps, ns);
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3); // [nope, n_tps, H, ns]
    ggml_tensor * q_lat = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
    cb(q_lat, "q_lat", il);

    ggml_tensor * q_rope = ggml_view_4d(ctx0, q, rot, H, n_tps, ns, q->nb[1], q->nb[2], q->nb[2]*n_tps, 0);
    q_rope = ggml_permute(ctx0, q_rope, 0, 2, 1, 3); // [rot, n_tps, H, ns]

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(hd)) : hparams.f_attention_scale;

    // s [G, n] -> s_h [n, 1, H, n4] with s_h[., h] = s[g(h)]
    auto s_per_head = [&](ggml_tensor * sf, int64_t n, int64_t n4) {
        sf = ggml_reshape_4d(ctx0, ggml_cont(ctx0, sf), 1, G, n, n4);
        sf = ggml_repeat_4d(ctx0, sf, rep, G, n, n4);                    // [rep, G, n, n4]: index g*rep + j = h
        sf = ggml_reshape_3d(ctx0, sf, H, n, n4);
        sf = ggml_cont(ctx0, ggml_transpose(ctx0, sf));                   // [n, H, n4]
        return ggml_reshape_4d(ctx0, sf, n, 1, H, n4);
    };

    ggml_tensor * o_lat = nullptr;

    if (gather && k_all->type == GGML_TYPE_Q4_1 && s_all->type == GGML_TYPE_F32 && mallard_fused_attn()) {
        // ------------------------------------------------------------ gathered read in one op (same math, fp32 softmax)
        const int64_t n_row = k_all->ne[0];                                                  // r + G*rot
        ggml_tensor * rows_all = ggml_view_2d(ctx0, k_all, n_row, n_kv, k_all->nb[2], 0);   // [r + G*rot, n_kv]
        ggml_tensor * s2       = ggml_view_2d(ctx0, s_all, G,     n_kv, s_all->nb[2], 0);   // [G, n_kv]
        ggml_tensor * q_rope_3 = ggml_view_3d(ctx0, q_rope, rot, n_tps, H, q_rope->nb[1], q_rope->nb[2], 0);
        ggml_tensor * mask_2   = ggml_view_2d(ctx0, kq_mask, n_kv, n_tps, kq_mask->nb[1], 0);
        ggml_tensor * top_k_2  = ggml_view_2d(ctx0, top_k, n_top_k, n_tps, top_k->nb[1], 0);
        ggml_tensor * t = ggml_mallard_sparse_attn(ctx0, q_lat, q_rope_3, rows_all, s2, top_k_2, mask_2, kq_scale); // [r, n_tps, H, 1]
        if (mallard_cache_dev_supports(k_all, t)) {
            o_lat = t;
        }
    }

    if (o_lat != nullptr) {
        cb(o_lat, "o_lat", il);
    } else if (gather) {
        // ------------------------------------------------------------ gathered read: k selected keys per query row
        const int64_t n_row = k_all->ne[0];                                                  // r + G*rot
        ggml_tensor * rows_all = ggml_view_2d(ctx0, k_all, n_row, n_kv, k_all->nb[2], 0);   // [r + G*rot, n_kv]
        ggml_tensor * s2       = ggml_view_2d(ctx0, s_all, G,     n_kv, s_all->nb[2], 0);   // [G, n_kv]

        for (int64_t t = 0; t < n_tps; ++t) {
            ggml_tensor * idx = ggml_view_1d(ctx0, top_k, n_top_k, t*top_k->nb[1]);         // [k] key cells

            ggml_tensor * rows = ggml_get_rows(ctx0, rows_all, idx);                         // [r + G*rot, k] f32
            cb(rows, "latent_gathered", il);
            ggml_tensor * c_g  = ggml_cont(ctx0, ggml_view_2d(ctx0, rows, r, n_top_k, rows->nb[1], 0));      // [r, k]
            ggml_tensor * kr_g = ggml_view_3d(ctx0, rows, rot, G, n_top_k,
                    ggml_row_size(rows->type, rot), rows->nb[1], ggml_row_size(rows->type, r));              // [rot, G, k]
            kr_g = ggml_cont(ctx0, ggml_permute(ctx0, kr_g, 0, 2, 1, 3));                                    // [rot, k, G]

            ggml_tensor * q_lat_t  = ggml_cont(ctx0, ggml_view_3d(ctx0, q_lat, r, 1, H,
                    q_lat->nb[1], q_lat->nb[2], t*q_lat->nb[1]));                                            // [r, 1, H]
            ggml_tensor * q_rope_t = ggml_cont(ctx0, ggml_view_3d(ctx0, q_rope, rot, 1, H,
                    q_rope->nb[1], q_rope->nb[2], t*q_rope->nb[1]));                                         // [rot, 1, H]

            ggml_tensor * kq = ggml_mul_mat(ctx0, c_g, q_lat_t);                             // [k, 1, H]
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
            kq = ggml_mul(ctx0, kq, s_per_head(ggml_get_rows(ctx0, s2, idx), n_top_k, 1));

            ggml_tensor * kq_rope = ggml_mul_mat(ctx0, kr_g, q_rope_t);                      // [k, 1, H]
            ggml_mul_mat_set_prec(kq_rope, GGML_PREC_F32);
            kq = ggml_add(ctx0, kq, kq_rope);
            cb(kq, "kq", il);

            // the causal mask at the selected cells (a row with fewer than k causal keys selects masked cells too)
            ggml_tensor * m_t = ggml_view_2d(ctx0, kq_mask, 1, n_kv, kq_mask->nb[0], t*kq_mask->nb[1]);
            m_t = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, m_t, idx), n_top_k, 1);         // [k, 1]

            kq = ggml_soft_max_ext(ctx0, kq, m_t, kq_scale, 0.0f);
            cb(kq, "kq_soft_max", il);

            ggml_tensor * c_t  = ggml_cont(ctx0, ggml_transpose(ctx0, c_g));               // [k, r]
            ggml_tensor * o_t  = ggml_mul_mat(ctx0, c_t, kq);                                // [r, 1, H]
            o_lat = o_lat ? ggml_concat(ctx0, o_lat, o_t, 1) : o_t;
        }
        o_lat = ggml_reshape_4d(ctx0, o_lat, r, n_tps, H, 1);
        cb(o_lat, "o_lat", il);
    } else {
        // ------------------------------------------------------------ whole-cache read
        // latent [r, n_kv, 1, ns] and rope keys [rot, n_kv, G, ns]: views into the packed rows
        ggml_tensor * c_all = ggml_view_4d(ctx0, k_all, r, n_kv, 1, ns,
                k_all->nb[2], k_all->nb[3], k_all->nb[3], 0);
        ggml_tensor * kr_all = ggml_view_4d(ctx0, k_all, rot, n_kv, G, ns,
                k_all->nb[2], ggml_row_size(k_all->type, rot), k_all->nb[3], ggml_row_size(k_all->type, r));

        c_all  = mallard_f32(ctx0, c_all);
        kr_all = mallard_f32(ctx0, kr_all);
        cb(c_all,  "latent_f32", il);

        // nope scores, scaled by the key's s_g
        ggml_tensor * kq = ggml_mul_mat(ctx0, c_all, q_lat); // [n_kv, n_tps, H, ns]
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        kq = ggml_mul(ctx0, kq, s_per_head(mallard_f32(ctx0, s_all), n_kv, ns)); // s_all [G, 1, n_kv, ns]

        ggml_tensor * kq_rope = ggml_mul_mat(ctx0, kr_all, q_rope); // [n_kv, n_tps, H, ns]
        ggml_mul_mat_set_prec(kq_rope, GGML_PREC_F32);

        kq = ggml_add(ctx0, kq, kq_rope);
        cb(kq, "kq", il);

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask_sel, kq_scale, 0.0f);
        cb(kq, "kq_soft_max", il);

        // softmax . c  ->  [r, n_tps, H, ns]
        ggml_tensor * c_t = ggml_cont(ctx0, ggml_transpose(ctx0, c_all)); // [n_kv, r, 1, ns]
        o_lat = ggml_mul_mat(ctx0, c_t, kq);
        cb(o_lat, "o_lat", il);
    }

    // W_uv,g o_lat -> [hd, n_tps, H, ns]
    ggml_tensor * o = ggml_mul_mat(ctx0, layer.wv_b, o_lat);
    if (n_tps == 1) {
        o = ggml_reshape_2d(ctx0, o, hd * H, n_tokens);       // [hd, 1, H, ns] is already [hd, H, 1, ns] in memory
    } else {
        o = ggml_permute(ctx0, o, 0, 2, 1, 3);                // [hd, H, n_tps, ns]
        o = ggml_cont_2d(ctx0, o, hd * H, n_tokens);
    }
    cb(o, "attn_pregate", il);

    o = ggml_mul(ctx0, o, ggml_sigmoid(ctx0, gate));
    cb(o, "attn_gated", il);

    o = build_lora_mm(layer.wo, o, layer.wo_s);
    cb(o, "attn_output", il);

    return o;
}
