#include "common.cuh"

// Obit Mallard decode kernels: the fused DSA indexer + top-k (GGML_OP_MALLARD_INDEXER_TOPK) and the absorbed MLA read
// over the selected keys (GGML_OP_MALLARD_SPARSE_ATTN).

void ggml_cuda_mallard_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mallard_indexer_topk_supported(int device, const ggml_tensor * dst);

void ggml_cuda_mallard_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mallard_sparse_attn_supported(int device, const ggml_tensor * dst);
