// llama-mallard-logits: run a token sequence through a model in fixed-size chunks and write logits (any model; the
// top-k dump and -ix are Mallard-specific). Used by tools/mallard/parity_tiny.py and the real-model GGUF parity.
//
//   llama-mallard-logits -m model.gguf -i tokens.i32 -o logits.f32 [-c chunk] [-p positions.i32]
//                        [-d n_decode -od decode.f32] [-k topk.i32 -kp topk_positions.i32]
//                        [-ctk type] [-ctv type] [-ix fp8emu] [-fa on|off|auto] [-t threads] [-ngl n]
//
// tokens.i32: raw int32 token ids. logits.f32: raw float32 [n_out, n_vocab], one row per output position in order
// (every position, or the sorted positions of -p). -c 1 is token-by-token decode, -c n_tokens a one-shot prefill.
// -d N: a second pass on a cleared cache that prefills the first n_tokens - N tokens in chunks and then decodes the last
// N one token at a time; their logits go to -od ([N, n_vocab]): decode vs prefill at the same positions.
// -k: during the first pass, dump the DSA top-k key set of every full-attention layer at the positions of -kp, as int32
// records [layer, position, k, k cell indices (unsorted)]. Only queries whose layer ran the indexer are dumped.
// -ix fp8emu: indexer keys in FORMAT.md's FP8 E4M3 + fp16 scale, emulated (LLAMA_MALLARD_IX_CACHE=fp8emu).
// -cap: during the first pass, at the positions of -cp, the per-token cache-write tensors of every full-attention layer
// as records [int32 kind, layer, position, n] + n float32: kind 0 = k_row (latent c | rope keys, before the q4_1
// write), 1 = the k-norm scalars s, 2 = the indexer key before its cache write (indexer_k_in), 3 = the indexer key as
// cached (indexer_k: the fp8emu values; with -ix unset it is the same tensor as kind 2 and comes as kind 3 only).

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static ggml_type parse_type(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && strcmp(name, s) == 0) {
            return (ggml_type) t;
        }
    }
    fprintf(stderr, "unknown type %s\n", s);
    exit(1);
}

static std::vector<int32_t> read_i32(const std::string & path) {
    std::vector<int32_t> out;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    int32_t v;
    while (fread(&v, sizeof(v), 1, f) == 1) { out.push_back(v); }
    fclose(f);
    return out;
}

struct topk_dump {
    FILE *             f      = nullptr;
    std::set<int32_t>  pos;            // positions to dump
    int32_t            pos0   = 0;     // position of the current ubatch's first token
    std::vector<int32_t> buf;
    int64_t            n_rec  = 0;
    // -cap: the cache writes' inputs and outputs (f32 rows) at the positions of -cp
    FILE *             fc     = nullptr;
    std::set<int32_t>  cpos;
    std::vector<float> fbuf;
    int64_t            n_cap  = 0;
};

// -cap record kinds: the Mallard graph's per-token cache inputs (before quantisation) and the fp8emu output
static int cap_kind(const char * name) {
    static const char * names[] = { "k_row-", "k_norm_scale-", "indexer_k_in-", "indexer_k-" };
    for (int k = 0; k < 4; ++k) {
        const size_t l = strlen(names[k]);
        if (strncmp(name, names[k], l) != 0 || !name[l]) {
            continue;
        }
        // exactly "<name>-<layer>": not the "(view)" / "(reshaped)" nodes derived from it
        bool digits = true;
        for (const char * c = name + l; *c; ++c) {
            digits = digits && *c >= '0' && *c <= '9';
        }
        if (digits) {
            return k;
        }
    }
    return -1;
}

// eval callback: ask for the "top_k-<il>" nodes of the Mallard graph, copy the selected rows out
static bool topk_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * d = (topk_dump *) ud;
    const bool is_topk = d->f && strncmp(t->name, "top_k-", 6) == 0 && t->type == GGML_TYPE_I32;
    const int  kind    = d->fc && t->type == GGML_TYPE_F32 ? cap_kind(t->name) : -1;
    if (ask) {
        return is_topk || kind >= 0;
    }
    if (kind >= 0) {
        if (!ggml_is_contiguous(t)) {
            return true;
        }
        const int32_t il = atoi(strchr(t->name, '-') + 1);
        const int64_t nr = t->ne[2] * t->ne[3];         // one row per token of the ubatch
        const int64_t n  = t->ne[0] * t->ne[1];
        d->fbuf.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, d->fbuf.data(), 0, ggml_nbytes(t));
        for (int64_t r = 0; r < nr; ++r) {
            const int32_t p = d->pos0 + (int32_t) r;
            if (!d->cpos.count(p)) {
                continue;
            }
            const int32_t hdr[4] = { kind, il, p, (int32_t) n };
            fwrite(hdr, sizeof(int32_t), 4, d->fc);
            fwrite(d->fbuf.data() + r*n, sizeof(float), n, d->fc);
            d->n_cap++;
        }
        return true;
    }
    if (!is_topk) {
        return true;
    }
    const int32_t il = atoi(t->name + 6);
    const int64_t k  = t->ne[0];
    const int64_t nr = t->ne[1] * t->ne[2] * t->ne[3];   // one sequence: rows = the ubatch's tokens in order
    d->buf.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, d->buf.data(), 0, ggml_nbytes(t));
    for (int64_t r = 0; r < nr; ++r) {
        const int32_t p = d->pos0 + (int32_t) r;
        if (!d->pos.count(p)) {
            continue;
        }
        const int32_t hdr[3] = { il, p, (int32_t) k };
        fwrite(hdr, sizeof(int32_t), 3, d->f);
        fwrite(d->buf.data() + r*k, sizeof(int32_t), k, d->f);
        d->n_rec++;
    }
    return true;
}

// decode tokens [lo, hi) in chunks; rows whose position is in `out` (all when out_all) are written to fo
static bool run(llama_context * ctx, const std::vector<llama_token> & tokens, int lo, int hi, int chunk,
                const std::set<int32_t> & out, bool out_all, int n_vocab, FILE * fo, topk_dump * td) {
    llama_batch batch = llama_batch_init(chunk, 0, 1);
    for (int b = lo; b < hi; b += chunk) {
        const int e = std::min(hi, b + chunk);
        batch.n_tokens = e - b;
        for (int j = 0; j < batch.n_tokens; ++j) {
            batch.token[j]     = tokens[b + j];
            batch.pos[j]       = b + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = fo && (out_all || out.count(b + j)) ? 1 : 0;
        }
        if (td) {
            td->pos0 = b;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed at %d\n", b);
            llama_batch_free(batch);
            return false;
        }
        for (int j = 0; j < batch.n_tokens; ++j) {
            if (batch.logits[j]) {
                fwrite(llama_get_logits_ith(ctx, j), sizeof(float), n_vocab, fo);
            }
        }
    }
    llama_batch_free(batch);
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, in_path, out_path, pos_path, dec_path, topk_path, topk_pos_path, ix_mode, fa = "off";
    std::string cap_path, cap_pos_path;
    int chunk = 0;
    int n_decode = 0;
    int threads = 4;
    int n_gpu_layers = 0;
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if      (a == "-m")   { model_path    = next(); }
        else if (a == "-i")   { in_path       = next(); }
        else if (a == "-o")   { out_path      = next(); }
        else if (a == "-p")   { pos_path      = next(); }
        else if (a == "-c")   { chunk         = atoi(next()); }
        else if (a == "-d")   { n_decode      = atoi(next()); }
        else if (a == "-od")  { dec_path      = next(); }
        else if (a == "-k")   { topk_path     = next(); }
        else if (a == "-kp")  { topk_pos_path = next(); }
        else if (a == "-cap") { cap_path      = next(); }
        else if (a == "-cp")  { cap_pos_path  = next(); }
        else if (a == "-t")   { threads       = atoi(next()); }
        else if (a == "-ngl") { n_gpu_layers  = atoi(next()); }
        else if (a == "-ctk") { type_k        = parse_type(next()); }
        else if (a == "-ctv") { type_v        = parse_type(next()); }
        else if (a == "-ix")  { ix_mode       = next(); }
        else if (a == "-fa")  { fa            = next(); }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || in_path.empty() || out_path.empty() || (n_decode > 0) != !dec_path.empty() ||
        topk_path.empty() != topk_pos_path.empty() || cap_path.empty() != cap_pos_path.empty() ||
        (fa != "on" && fa != "off" && fa != "auto")) {
        fprintf(stderr, "usage: %s -m model.gguf -i tokens.i32 -o logits.f32 [-c chunk] [-p positions.i32] "
                "[-d n -od decode.f32] [-k topk.i32 -kp positions.i32] [-cap cap.bin -cp positions.i32] [-ctk t] [-ctv t] [-ix fp8emu] [-fa on|off|auto] "
                "[-t n] [-ngl n]\n", argv[0]);
        return 1;
    }
    if (!ix_mode.empty()) {
        setenv("LLAMA_MALLARD_IX_CACHE", ix_mode.c_str(), 1);
    }

    const std::vector<llama_token> tokens = read_i32(in_path);
    const int n_tokens = (int) tokens.size();
    if (n_tokens == 0) { fprintf(stderr, "no tokens\n"); return 1; }
    if (chunk <= 0 || chunk > n_tokens) { chunk = n_tokens; }
    if (n_decode >= n_tokens) { fprintf(stderr, "-d must be below the token count\n"); return 1; }

    std::set<int32_t> out_pos;
    if (!pos_path.empty()) {
        for (int32_t p : read_i32(pos_path)) {
            if (p < 0 || p >= n_tokens) { fprintf(stderr, "position %d out of range\n", p); return 1; }
            out_pos.insert(p);
        }
    }

    topk_dump td;
    if (!topk_path.empty()) {
        for (int32_t p : read_i32(topk_pos_path)) { td.pos.insert(p); }
        td.f = fopen(topk_path.c_str(), "wb");
        if (!td.f) { fprintf(stderr, "cannot open %s\n", topk_path.c_str()); return 1; }
    }
    if (!cap_path.empty()) {
        for (int32_t p : read_i32(cap_pos_path)) { td.cpos.insert(p); }
        td.fc = fopen(cap_path.c_str(), "wb");
        if (!td.fc) { fprintf(stderr, "cannot open %s\n", cap_path.c_str()); return 1; }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "failed to load %s\n", model_path.c_str()); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_tokens;
    cparams.n_batch         = chunk;
    cparams.n_ubatch        = chunk;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = threads;
    cparams.n_threads_batch = threads;
    cparams.type_k          = type_k;
    cparams.type_v          = type_v;
    cparams.flash_attn_type = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED :
                              fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.no_perf         = true;
    if (td.f || td.fc) {
        cparams.cb_eval           = topk_cb;
        cparams.cb_eval_user_data = &td;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create the context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE * fo = fopen(out_path.c_str(), "wb");
    if (!fo) { fprintf(stderr, "cannot open %s\n", out_path.c_str()); return 1; }
    const bool ok = run(ctx, tokens, 0, n_tokens, chunk, out_pos, out_pos.empty(), n_vocab, fo,
                        td.f || td.fc ? &td : nullptr);
    fclose(fo);
    if (td.f) {
        fclose(td.f);
        fprintf(stderr, "wrote %lld top-k records to %s\n", (long long) td.n_rec, topk_path.c_str());
        td.f = nullptr;
    }
    if (td.fc) {
        fclose(td.fc);
        fprintf(stderr, "wrote %lld capture records to %s\n", (long long) td.n_cap, cap_path.c_str());
        td.fc = nullptr;
    }
    if (!ok) { return 1; }
    fprintf(stderr, "wrote %d x %d logits to %s\n", out_pos.empty() ? n_tokens : (int) out_pos.size(), n_vocab,
            out_path.c_str());

    if (n_decode > 0) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int split = n_tokens - n_decode;
        FILE * fd = fopen(dec_path.c_str(), "wb");
        if (!fd) { fprintf(stderr, "cannot open %s\n", dec_path.c_str()); return 1; }
        const std::set<int32_t> none;
        const bool ok2 = run(ctx, tokens, 0, split, chunk, none, false, n_vocab, nullptr, nullptr) &&
                         run(ctx, tokens, split, n_tokens, 1, none, true, n_vocab, fd, nullptr);
        fclose(fd);
        if (!ok2) { return 1; }
        fprintf(stderr, "wrote %d x %d decode logits to %s\n", n_decode, n_vocab, dec_path.c_str());
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
