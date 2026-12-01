#include "common.cuh"

// Obit Mallard decode kernels: the fused DSA indexer + top-k (GGML_OP_MALLARD_INDEXER_TOPK) and the absorbed MLA read
// over the selected keys (GGML_OP_MALLARD_SPARSE_ATTN).

void ggml_cuda_mallard_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mallard_indexer_topk_supported(int device, const ggml_tensor * dst);

void ggml_cuda_mallard_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mallard_sparse_attn_supported(int device, const ggml_tensor * dst);

// GGML_OP_MALLARD_SPARSE_ATTN for ubatches of more than MALLARD_PF_MIN_ROWS query rows (mallard-prefill.cu): one CTA
// per row over all of its keys. Returns false where no prefill kernel serves the shape (the decode kernel runs then).
static constexpr int64_t MALLARD_PF_MIN_ROWS = 8;
bool ggml_cuda_mallard_sparse_attn_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// GGML_OP_MALLARD_INDEXER_TOPK's scores for prompt-sized ubatches on tensor cores (mallard-prefill.cu): q8_0 keys
// stored contiguously, d 64 / 128, 1-8 heads. scores [n_rows, n_kv] f32 (row stride n_kv), mask added.
bool ggml_cuda_mallard_ix_score_prefill_supported(int device, const ggml_tensor * q, const ggml_tensor * k);
void ggml_cuda_mallard_ix_score_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * mask, float * scores);

// the key-norm scale chain [cpy bf16 -> cpy f32 ->] sqr -> mean -> scale -> log -> scale -> exp -> mul(x, s) -> mul(., w)
// in one kernel: kd = the chain's f32 input (rows of ncols), s_out = the exp node, y = the last mul (same bits as the chain)
void ggml_cuda_mallard_knorm(ggml_backend_cuda_context & ctx, const ggml_tensor * kd, int ncols, bool bf16,
        float sc0, float b0, float sc1, float b1,
        const ggml_tensor * x, const ggml_tensor * w, ggml_tensor * s_out, ggml_tensor * y);
