# Obit Mallard in llama.cpp (`obit_llama.cpp`)

This fork adds the `mallard` architecture: **Obit Mallard 1.0** is Qwen3.5 with its full-attention layers converted
to a compressed-KV design. Those layers use an MLA latent cache with a per-layer rank and one rope key per kv group
(R4), read through a DeepSeek-V3.2-style DSA lightning indexer with top-k selection. The Gated-DeltaNet layers, FFNs,
norms and embeddings are Qwen3.5's.

The authoritative description of the model is `release/mallard/FORMAT.md` in the Mallard release, together with its
reference implementation `modeling_mallard.py`. This document covers the port.

Status:

| Area | State |
|---|---|
| Arch, converter, quantize rules | Done. |
| CPU parity on a tiny random model | Passes (see [Parity](#parity)). |
| UD 3.1 recipe tool | Done (see [Quantization](#quantization)). |
| CUDA | Runs end to end on A40 and H100 (section 6). Decode and prefill use fused Mallard kernels (indexer + top-k, sparse read). |
| Real-model (9B / 27B) parity | 9B run on H100 (section 3.1). |
| Speculative decoding | Works with Qwen's own MTP head (section 6.1). |

## Performance

This section compares stock llama.cpp, this fork, and the hardware limit for Mallard. It is updated as kernels land.

- **Card:** one NVIDIA A40 (sm_86, 48 GB), CUDA 12.1, gcc 11.
- **Benchmark:** `llama-bench -ngl 99 -p 512 -n 128 -d <depth>`, with 2 repetitions at depth 0 and 1 at the other depths.
- **Stock llama.cpp:** this fork's upstream base (4d9176092d), Qwen3.5-9B / Qwen3.8-27B UD-Q4_K_XL, run with its defaults
  (`-ub 512`, `-fa auto`, f16 K/V).
- **This fork:** Obit-Mallard-1.0-9B / 27B UD-Q4_K_XL, llama-bench defaults (`-ub 512`), at two points:
  - blocked prefill: `mallard` at 92e6ec45, stock ops in the decode read;
  - fused decode ops: the fused indexer + top-k and sparse-attention read plus the small-kernel fusions (section 1.2,
    "Fused decode ops") on top of the blocked prefill, default settings.
- **Absolute max:** the A40 limit for the Mallard model at that depth (see [Absolute max](#absolute-max)). Both
  quants are the same Unsloth Dynamic 3.1 recipe.

9B, tokens per second (2026-12-01). Mallard's weights are 67 MB smaller:

| test | stock llama.cpp, Qwen3.5-9B | this fork, blocked prefill | this fork, fused decode ops | absolute max, Mallard 9B | fork % of max |
|---|---|---|---|---|---|
| pp512 | 3,671 | 3,416 | 3,437 | 21,189 | 16.2% |
| tg128 | 87.8 | 81.6 | 84.0 | 108.3 | 77.5% |
| pp512 @ d8192 | 3,544 | 1,759 | 1,831 | 17,066 | 10.7% |
| tg128 @ d8192 | 84.1 | 49.2 | 82.5 | 107.7 | 76.6% |
| pp512 @ d32768 | 2,971 | 559 | 570 | 16,317 | 3.5% |
| tg128 @ d32768 | 74.9 | 39.9 | 80.7 | 107.2 | 75.3% |
| pp512 @ d131072 | 1,816 | 214 | 221 | 13,880 | 1.6% |
| tg128 @ d131072 | 52.2 | 23.0 | 75.4 | 105.3 | 71.6% |

27B, tokens per second (2026-12-01). The rows compare Qwen3.8-27B with Mallard 27B, both UD-Q4_K_XL; Mallard's
weights are 123 MB smaller:

| test | stock llama.cpp, Qwen3.8-27B | this fork, blocked prefill | this fork, fused decode ops | absolute max, Mallard 27B | fork % of max |
|---|---|---|---|---|---|
| pp512 | 1,227 | 1,159 | 1,173 | 6,045 | 19.4% |
| tg128 | 30.0 | 28.0 | 28.7 | 34.6 | 82.8% |
| pp512 @ d8192 | 1,173 | 641 | 672 | 5,024 | 13.4% |
| tg128 @ d8192 | 29.1 | 17.4 | 28.4 | 34.5 | 82.4% |
| pp512 @ d32768 | 978 | 211 | 217 | 4,891 | 4.4% |
| tg128 @ d32768 | 27.0 | 15.0 | 28.1 | 34.4 | 81.6% |
| pp512 @ d131072 | 578 | 103 | 106 | 4,426 | 2.4% |
| tg128 @ d131072 | 20.7 | 9.7 | 27.0 | 34.0 | 79.5% |

"fork % of max" is for the fused decode ops column. The fused ops are decode-only: the same-run 9B blocked-prefill
build gave pp512 1,836 / 571 / 221 and tg128 49.0 / 39.8 / 23.0 at 8k / 32k / 131k, so the prefill differences
between the two fork columns are run-to-run spread.

**Where the fork stands.** With the fused decode ops, decode is at parity with stock llama.cpp on stock Qwen at 8k
(within run-to-run spread) and faster from 32k on: 9B 1.08x at 32k and 1.44x at 131k, 27B 1.04x and 1.31x. At depth 0,
before the indexer runs, it is about 4% slower. Prefill is still slower at every depth. What remains:

1. **Decode overhead in each converted layer: fixed by the fused decode ops.** At 8k the blocked-prefill build
   decoded 35 tok/s slower than stock. That gap was not cache reads but stock-op plumbing:
   - casting the q8_0 indexer keys to f32;
   - a CUB top-k over all scores;
   - a separate gather, dequant, matmul, softmax and matmul for the 4,096 selected rows.

   `ggml_mallard_indexer_topk` reads the stored keys directly and `ggml_mallard_sparse_attn` reads the selected q4_1
   rows in one kernel (section 1.2). The decode-side cost that is left at 8k is next.
2. **Prefill is built from stock ops.** Prefill runs in blocks of prompt rows, so its scratch memory is bounded
   (section 1.2): a dense read of the whole cache while a block of at least 16 rows fits a 256 MB score budget, and a
   gather of each row's 4,096 selected latent rows beyond that. The gather made pp512 at 131k 1.4x (9B) and 1.6x
   (27B) faster than the old one-shot whole-cache read, and the bounded blocks cost 6-12% at 8k-32k (old read on the
   same build: 9B 1,905 / 632, 27B 682 / 233 tok/s at 8k / 32k). Both reads still materialize f32 rows and scores
   in global memory. Fix: one fused sparse-attention kernel that reads the q4_1 rows directly.
3. **Speculative verify rows each run their own top-k.** Fix: score the 2-4 verify rows in one indexer pass.

### Absolute max

The absolute max is the fastest the A40 can run the model at that depth. It is computed from the bytes and flops the
model has to touch, using the same roofline accounting as our own inference engine.

- **Decode:** bytes read per token divided by the A40's measured streaming bandwidth of 587 GB/s (696 GB/s nominal).
  Each object is counted once:
  - every served weight except `token_embd`;
  - the Gated-DeltaNet recurrent and conv states, read and written (105 MB per token on the 9B);
  - the cache:
    - for Mallard, the fp8 indexer key of every past token (130 B per layer) plus the 4,096 selected latent records;
    - for stock Qwen, the f16 K/V of every past token.
- **Prefill:** for each op family, the larger of flops / peak and bytes / 696 GB/s:
  - weight GEMMs at the int8 tensor peak (299 TOPS);
  - attention and indexer scores at the f16 tensor peak (150 TFLOPS);
  - the indexer is counted at 2 planes, because the exact fp8 scores need two f16 passes on sm_86;
  - sparse attention over the 4,096 selected keys is counted at 4r + 128 flops per (query, key, head).

The same accounting for stock Qwen on the same card:

| max, tok/s | stock Qwen (f16 KV) | Mallard |
|---|---|---|
| 9B tg128 at depth 0 / 8k / 32k / 131k | 107 / 102 / 90 / 60 | 108 / 108 / 107 / 105 |
| 9B pp512 at depth 0 / 8k / 32k / 131k | 21.5k / 18.6k / 13.3k / 6.2k | 21.2k / 17.1k / 16.3k / 13.9k |
| 27B tg128 at depth 0 / 8k / 32k / 131k | 34.3 / 33.3 / 30.5 / 22.9 | 34.6 / 34.5 / 34.4 / 34.0 |
| 27B pp512 at depth 0 / 8k / 32k / 131k | 6.0k / 5.3k / 4.0k / 2.0k | 6.0k / 5.0k / 4.9k / 4.4k |

Stock Qwen's limit falls with depth because every token rereads the whole f16 cache, 4.3 GB at 131k. Mallard's limit
stays nearly flat. With the right kernels, Mallard at 131k can decode up to 1.75x faster than stock Qwen on the 9B and
1.5x on the 27B, and prefill up to 2.2x faster on both. Below about 14k tokens of context, a dense f16 attention costs less compute than Mallard's 4,096-key sparse
attention, so stock Qwen keeps a small prefill edge there.

Stock llama.cpp already runs at 82-90% of stock Qwen's decode limit, so the speedup has to come from this fork's
kernels.

## 1. Design

### 1.1 GGUF

`general.architecture = mallard`. The converter writes every Qwen3.5 key, plus:

| key | meaning |
|---|---|
| `mallard.attention.kv_lora_rank` | **per-layer array** of the latent rank r_l; 0 on GDN layers |
| `mallard.attention.rope_group_count` | rope keys cached per token (= kv groups; R4 only) |
| `mallard.attention.indexer.head_count` / `key_length` | indexer heads H_I, head dim d_I |
| `mallard.attention.indexer.rope_dimension_count` | RoPE dims of the indexer q / k (the first ones, NeoX) |
| `mallard.attention.indexer.head_weight` | the constant head weight (0.25); top-k does not depend on it |
| `mallard.attention.indexer.top_k` | DSA k (4096) |

Every shape comes from the metadata: hidden size, heads, groups, head dim, rope dims, the rank array, the indexer
dims and the GDN geometry. Nothing is specific to the 9B. Mallard-27B (64 layers, full attention at 3..63 step 4,
hidden 5120, 24 q heads / 4 groups, head 256, GDN 16 k-heads / 48 v-heads) loads through the same code path.

Tensors in a converted layer, as ggml `ne`:

| GGUF tensor | from HF (`self_attn.`) | ne |
|---|---|---|
| `attn_q` | `q_proj` (per head [q, gate]) | {D, 2·H·hd} |
| `attn_q_norm`, `attn_k_norm` | `q_norm`, `k_norm` (+1 baked in, as Qwen3.5) | {hd} |
| `attn_k` | `k_scale_proj` (the frozen dense k_proj; only its per-group RMS is used) | {D, G·hd} |
| `attn_kv_a_mqa` | `[kv_a_proj ; k_rope_proj.reshape(G·rot, D)]` | {D, r + G·rot} |
| `attn_k_b` | `k_b_proj.transpose(1, 2)` | {nope, r, G} |
| `attn_v_b` | `v_b_proj` | {r, hd, G} |
| `attn_output` | `o_proj` | {H·hd, D} |
| `indexer.attn_q_b`, `indexer.attn_k` | `indexer.q_proj`, `indexer.k_proj` | {D, H_I·d_I}, {D, d_I} |

`k_norm` is kept as its own tensor rather than folded into W_kr / W_uk. Folding would add a bf16 rounding of the
product that the reference does not have, and applying it in the graph costs one broadcast multiply.

### 1.2 Graph (`src/models/mallard.cpp`)

The GDN layers reuse Qwen3.5's builders: `llama_model_mallard` derives from `llama_model_qwen35`. A converted layer,
with h the attn_norm output and g = h / (H/G) the group of head h:

```
q, gate   = attn_q h;  q = rmsnorm(q) * q_norm;  q[:rot] = rope(q[:rot])          (Qwen3.5's query side)
s_g       = rsqrt(mean((attn_k h)_g^2) + eps)                                    fp32
c | kr    = attn_kv_a_mqa h;   kr_g = rope(s_g * k_norm[:rot] * kr_g)
cache row = [ c | kr ] (latent type);  s -> f32 side cache;  k_I = rope(indexer.attn_k h) -> indexer cache

read (absorbed):  q~_h = W_uk,g^T (k_norm[rot:] * q_nope_h)
                  score = (s_g * q~_h . c + q_rope_h . kr_g) / sqrt(hd)
                  o_h   = W_uv,g (softmax(score + mask_topk) . c);   out = attn_output(o * sigmoid(gate))
```

DSA selection runs when n_kv > k:

```
I = sum_j ReLU(q_I,j . k_I)
```

The constant head weight is dropped because top-k is scale invariant. Exact zeros (ReLU ties) are replaced by
-(cell + 1), so ties at the k-th value go to the lowest key index, as FORMAT.md requires. Then:

```
causal mask -> ggml_top_k -> set_rows (as llm_graph_context::build_attn for DSA) -> mask_topk
```

Rows with t + 1 <= k select every causal key automatically. When n_kv <= k the indexer is skipped (the dense rule).

Flash attention is forced off for this arch. The per-key, per-group scalar s multiplies only the nope part of the
score, so it does not fit an FA kernel without rebuilding K.

**Decode gather (FORMAT.md §4.7).** When n_kv > k, a single sequence is in the ubatch and it has at most 8 query rows
(token-by-token decode, small speculative batches), the read skips the whole-cache path. Instead, for each query row:

```
idx      = top_k row t                                   (k cell indices)
rows     = get_rows(cache rows, idx) -> f32 [r + G·rot, k]   c_g = rows[:r], kr_g = rows[r:]
s_g      = get_rows(s, idx);  mask_g = get_rows(kq_mask row t, idx)   (causal mask; the selection is the gather)
o_t      = c_g^T softmax((s_g * q~ . c_g + q_rope . kr_g) / sqrt(hd) + mask_g)
```

The cost per token is set by k, not by n_kv: it dequantizes 4,096 latent rows instead of the whole cache and builds
no n_kv-wide score or top-k mask. The math is identical to the whole-cache read: masked keys contribute exp(-inf) = 0
there. Below k the whole-cache read is used. `LLAMA_MALLARD_DECODE_GATHER=0` switches the gather off (the old
whole-cache decode, for comparison).

**Blocked prefill.** When n_kv > k, ubatches of more than 8 rows from a single sequence (the default unified cache)
run the indexer, top-k and read in blocks of prompt rows. The scratch memory is then bounded by the block, not by
ubatch x n_kv x heads. That product was about 8 GB at 262k with `-ub 128` on the 27B. Each block uses one of two reads:

- **dense:** the whole-cache read above, on the block's rows. Blocks hold `budget / (n_kv · 16 · H)` rows; rows x
  heads go in the GEMMs' N dimension. Used while a block keeps at least 16 rows.
- **gather:** the decode gather batched over a block of `LLAMA_MALLARD_PREFILL_BLOCK` rows (default 8). P · c is an
  outer-product GEMM over the k gathered rows, so no transposed copy is made. Cost per row does not grow with n_kv.

`LLAMA_MALLARD_PREFILL_DENSE_MB` sets the budget (default 256; higher is a little faster at 8k-32k, 0 always
gathers). `LLAMA_MALLARD_PREFILL_GATHER=0` restores the one-shot whole-cache read.

On an A40, against the one-shot read:
- KL at 8k is inside the engine's own floor (the one-shot read against itself at `-ub 256`): 9B 3.9e-3 dense /
  5.6e-3 gather vs 5.9e-3; 27B 2.8e-3 / 3.1e-3 vs 3.7e-3.
- Perplexity at 32k is the same: 9B 6.857 vs 6.855, 27B 6.159 vs 6.163.
- Peak GPU memory at 262k, all layers on the GPU, `-np 1`, default `-ub`, with a 100k-token prompt: 9B 7.6 GiB
  (17.2 at `-ub 256` before), 27B 19.8 GiB (27.5 at `-ub 128` before).

**Fused decode ops.** On the gather path two ggml ops replace the stock-op chains above (CPU reference + CUDA kernels in
`ggml/src/ggml-cuda/mallard.cu`, both checked by `test-backend-ops`):

- `ggml_mallard_indexer_topk(q_I, k_I cache, mask, k)`: I = sum_j ReLU(q_I,j . k_I) + mask, then the top k cells in
  ascending cell order. It reads the indexer cache as stored (q8_0, f16 or f32): there is no whole-cache cast, no
  n_kv-wide score tensor in the graph and no full argsort. Scores are exact fp32 products summed in a fixed order
  (no TF32); ties, including every ReLU zero, go to the lowest cell, the same rule as the stock-op path. The CUDA
  top-k is a radix select (11/11/10-bit passes) spread over several CTAs per query row; all query rows of a ubatch
  (speculative verify, up to 8) share one pass over the keys.
- `ggml_mallard_sparse_attn(q~, q_rope, cache rows, s, idx, mask, scale)`: the absorbed read over the selected cells
  in one kernel. It gathers the selected q4_1 rows with cp.async (the next 32-key tile is in flight while one
  computes), dequantizes the latent straight into f16 tensor-core MMA fragments as hi/lo pairs (x = hi + lo, fp32
  accumulation: near-fp32 products, relative error ~3e-7 on o_lat), computes the rope term q_rope . kr_g in fp32 from
  the staged codes, and runs an fp32 online softmax between the two products. The keys are split over CTAs and merged
  by a small reduce kernel. The output is o_lat [r, n_tps, H], so W_uv stays a mul_mat.

On CUDA the indexer op needs sm_70+ and the read sm_80+, each within the device's opt-in shared memory per block, in a
build that has device code for that arch. Where the device holding a layer's cache cannot run an op, the graph builds
the stock-op chain for it instead (and on other backends).

`LLAMA_MALLARD_FUSED_INDEXER=0` / `LLAMA_MALLARD_FUSED_ATTN=0` fall back to the stock-op chains (for parity runs).
`GGML_CUDA_MALLARD_ATTN_F16=1` makes the read round q~, c and P to f16 once instead of splitting them (o_lat error ~1e-4 relative, which W_uv / W_o grow to ~2e-3 at the attention
output). `GGML_CUDA_MALLARD_ATTN_PRECISE` sets how the read accumulates. A tensor core's f32 accumulator is not
IEEE-rounded, so its error grows with the length of an accumulation chain.
- 0: one accumulator chain per split for c^T P (up to the split's key count) and for the scores (r/8 latent lanes per
  warp), and an fp32 split merge.
- 1: a fresh accumulator per 32-key tile of c^T P, added to the running output with an fp32 fma, and the split merge
  (weights, their sum, the weighted partials) in fp64.
- 2 (default): as 1, plus a fresh accumulator per 16-lane latent slice of the scores, summed with fp32 adds.

Measured on the 9B (A40, wiki at 32k, 24 decode rows x 16 heads at the first converted layer), o_lat rel-L2 error vs an
fp64 recompute from the same inputs, median / max: 0 = 5.6e-7 / 3.1e-6, 1 = 3.9e-7 / 2.8e-6, 2 = 2.9e-7 / 1.0e-6
(the stock-op read with TF32 off: 9.4e-8 / 6.5e-7). tg128 at depth 32768 costs 1.2% (9B) and 1.0% (27B) for mode 2
vs mode 0.

`GGML_CUDA_MALLARD_TOPK_COOP=0` launches the top-k without the cooperative-launch guarantee (its CTAs then
rely on all of them being resident, which the launch size already ensures). `GGML_CUDA_MALLARD_TOPK_CPR` and
`GGML_CUDA_MALLARD_ATTN_MIN_KEYS` override the CTA split of the top-k and of the read (tuning only).

**Fused prefill ops.** When n_kv > k, ubatches of more than 8 rows from a single sequence (q4_1 latent cache) run the
same two ops over all of their rows at once, in place of the blocked prefill. On CUDA both ops have prompt-sized
kernels (`ggml/src/ggml-cuda/mallard-prefill.cu`):

- indexer scores on tensor cores: the q8_0 key codes are exact in f16 and go into m16n8k16 MMAs against the query
  split into two f16 planes (a power-of-two-scaled high plane and its residual). Each 32-key-dim block gets a fresh
  fp32 accumulator, folded in with the block's scale d. The ReLU, head sum and mask follow in fp32. The rows go in
  chunks, so the f32 score buffer stays within `GGML_CUDA_MALLARD_IX_SCORE_MB` (default 256) instead of growing with
  n_rows x n_kv. The top-k is the decode op's radix select with the same tie rule. Keys other than q8_0 (d 64 / 128,
  1-8 heads), or pre-sm_80 devices, use the decode op's SIMT scores.
- sparse read: one CTA per query row over all of its selected keys, with plain f16 tensor-core operands (dequantized
  latent, query, P) and fp32 accumulation and softmax. Before the read, a small kernel compacts each row's selection
  to its unmasked cells. There are two variants: v16 (16-key tiles, three tiles in flight; 9B 16 heads x r 1024, 27B
  24 heads x r 640) and v9 (32-key tiles; other ranks up to 1024 with 8 / 16 / 24 heads). Other shapes use the decode
  kernel.

Ubatches whose cache still fits in k (n_kv ≤ 4,096, so every row reads all of its cells) keep the whole-cache read.
Inside a fused ubatch, a row with t + 1 ≤ k selects all of its cells, which gives the same read.

All layers pass the graph's one KQ mask itself, not a per-layer view of it. The scheduler copies a host input to the
device once per source tensor, so a view per layer would cost an n_kv x n_tps copy per layer (512 MiB per layer at
262k, `-ub 512`) and its transfer on every ubatch. With the shared mask, peak memory at the defaults is the same as
the blocked prefill's (llama-server at 262k on the A40, GPU memory after an 8k request: 9B 7,851 MiB vs 7,893, 27B
20,743 MiB vs 20,773).

KL against the blocked prefill (A40, wiki, TF32 off). The floor is the blocked prefill against itself at `-ub 256`.

| model, context | mean KLD | p99 | p99.9 | KLD > 1 | same top |
|---|---|---|---|---|---|
| 9B, 8k | 4.8e-3 (floor 7.9e-3) | 0.031 (0.042) | 0.14 (0.19) | 1 (4) | 97.29% (97.13%) |
| 27B, 8k | 3.1e-3 (3.8e-3) | 0.035 (0.038) | 0.10 (0.15) | 0 (0) | 97.94% (97.83%) |
| 9B, 32k x 6 | 6.0e-3 (6.8e-3) | 0.039 (0.042) | 0.16 (0.21) | 20 (33) | 96.74% (96.49%) |

`LLAMA_MALLARD_FUSED_PREFILL=0` keeps the blocked prefill. `GGML_CUDA_MALLARD_ATTN_PREFILL` picks the read: 1
(default) is v16 where it serves and v9 elsewhere, 9 is v9 everywhere, and 0 is the decode kernel for every ubatch.
`GGML_CUDA_MALLARD_IX_TC=0` scores with the SIMT kernel (the decode op's exact fp32 chains).

**Small-kernel fusions (ggml-cuda, decode).** Each is bit-identical to the ops it replaces (same fp32 expressions and
reduction order; `test-backend-ops` cases `CPY` bf16 round trip, `ROPE_BF16_ROUND`, `MALLARD_KNORM`), and
`GGML_CUDA_MALLARD_FUSE=0` turns them all off:

- the graph rounds five activations to bf16 per converted layer (`mallard_bf16`, a cast to bf16 and back); each such
  cast pair is one kernel (`ggml_cuda_cpy_f32_bf16_f32`);
- a NeoX rope followed by that cast pair is one rope kernel that rounds its output;
- the k-norm chain (optional bf16 pair, sqr, mean, scale, log, scale, exp, then x * s * w) is one kernel
  (`ggml_cuda_mallard_knorm`): it writes s and the scaled rope keys.

The CUDA backend also reuses a q8_1 copy of a mat-vec input across consecutive matmuls that read the same unchanged
activation (Q/K/V-style fan-outs, the gate and up projections), on any model: a small per-context cache keyed by the
tensor's data pointer, shape and strides, dropped when any node writes over it, and only for operands of the graph's
own nodes (never for backend scratch such as the per-expert copies of the mul_mat_id fallback). The products are
identical (the copy is the same bytes); the gain is ≈1% of decode on the A40. `GGML_CUDA_Q8_1_REUSE=0` turns it off. Likewise the first NeoX rope of a graph evaluation stores
its (cos, sin) per (token, pair) and later ropes with the same positions and parameters (including the fused
rms_norm -> mul -> rope) read them: this tree computes RoPE angles in double precision (§2), which costs ~4 us per rope
on the A40's fp64 units, and Mallard runs four ropes per converted layer. Same values, same bits
(`test-backend-ops -o ROPE_SHARED`); `GGML_CUDA_ROPE_CACHE=0` turns it off. The rotation itself is written with
explicit fma / mul intrinsics (`rope_rotate` in rope.cu: x0 cos fused with the rounded x1 sin, x0 sin fused with the
rounded x1 cos), the contraction the compiler chose before. Left implicit, the choice of which product to fuse follows
the shape of the surrounding code: moving the angle into a helper once flipped it in the fused rms_norm -> mul -> rope
kernel and changed Mallard's greedy text with every new path off.

### 1.3 Cache

The cache is a `llama_memory_hybrid_idx` with three parts:

- **Attention part:** a `llama_kv_cache` with private hparams, one "head" per token per layer.
  - K row: `[c (r_l) | kr (G·rot)]`.
  - V row: `[s (G)]` in f32.
- **Recurrent part:** the GDN states, unchanged.
- **Indexer part:** the indexer key cache, which follows the attention cache cell for cell.

`-ctk` selects the latent type and `-ctv` the indexer key type. Their f16 default maps to FORMAT.md's formats:

| | latent + rope keys | k_norm scalars s | indexer keys |
|---|---|---|---|
| FORMAT.md | q4_1 g32 | 4 × fp32 | FP8 E4M3 + fp16 scale (130 B) |
| llama.cpp default | `q4_1` (block_q4_1, byte-identical layout) | f32 | `q8_0` (136 B for d_I 128) |
| `LLAMA_MALLARD_KV_EXACT=1` | `-ctk` as given (e.g. f32) | f32 | `-ctv` as given |
| `LLAMA_MALLARD_IX_CACHE=fp8emu` | (unchanged) | f32 | FORMAT.md's FP8 E4M3 + fp16 scale, emulated, held in f32 (512 B) |

**Bytes per token (9B, 8 converted layers, ranks 768/1024/768/768/1024/768/512/512):**

| | latent | rope keys | s | indexer | total |
|---|---|---|---|---|---|
| FORMAT.md (FP8 keys) | 3,840 | 1,280 | 128 | 1,040 | **6,288** |
| llama.cpp default (q8_0 keys) | 3,840 | 1,280 | 128 | 1,088 | **6,336** (+48 B, +0.8%) |
| old accounting (bf16 s) | | | 64 | 1,040 | 6,224 |

The general formula per converted layer is 20·r/32 + 20·G·rot/32 + 4·G + 34·d_I/32. For the 27B (16 layers, G = 4,
rot 64, d_I 128) that gives 0.625 · Σr + 16 · 312 B/token.

**q8_0 vs FP8 for the indexer keys.** ggml has no FP8 type. q8_0 (32-blocks, fp16 scale) is the closest stock type
with CPU and CUDA kernels. It costs +6 B per token per layer and is about 5x more accurate than FP8 E4M3 with one
absmax scale:

| keys | FP8 E4M3 relative RMS error | q8_0 relative RMS error |
|---|---|---|
| Gaussian | 2.57% | 0.53% |
| The tiny model's keys | 2.52% | 0.54% |

Being more accurate is not the same as matching: the model was healed and evaluated with FP8 keys, and near-tie
top-k selections differ between the two formats (see Parity, `default` rows).

**fp8emu: the FP8 parity reference (opt-in, not a release format).** `LLAMA_MALLARD_IX_CACHE=fp8emu` (or
`llama-mallard-logits -ix fp8emu`) packs the indexer keys exactly as FORMAT.md does, in the graph:

- σ = fp16(absmax / 448), or 1 for an all-zero key;
- codes = E4M3(k / σ), round to nearest even, saturating at 448;
- the stored value is code·σ.

The E4M3 rounding is a Veltkamp split to 4 significant bits for |y| > 2⁻⁶, plus multiples of 2⁻⁹ in the subnormal
range. A code has at most 4 significant bits and σ has 11, so code·σ is exact in fp32. The cache holds those values in
f32, which costs 512 B per layer instead of 130; at 9.3 kB/token on the 9B this is a parity tool, not a format.

On the CPU this matches the reference's `fp8_pack` / `fp8_unpack` bit for bit (`tools/mallard/test_cachefmt.py`:
random rows at three scales, heavy tails, every E4M3 midpoint, saturation, σ rounding, zero rows, σ underflow,
fp16-subnormal σ; a tiny negative value is stored as −0, as the reference's sign(v)·r). ggml-cuda's division is IEEE in
this tree (below), so CUDA is expected to match too; `test_cachefmt.py --dev gpu` checks it. q8_0 stays the default
unless the real-model rule in §3.1 says otherwise. The fallback is a real 1-byte FP8 storage type with CPU and CUDA
kernels.

**q4_1 cache rounding = FORMAT.md §5.1.** The KV-cache writes (`set_rows` / `cpy` to q4_1, i.e. the CPU
`quantize_row_q4_1` and CUDA `quantize_f32_q4_1_block`) use the reference's rule: d = (max − min) / 15 in fp32 (1 for a
constant block), q = clamp(round-half-even((x − min) / d), 0, 15) with an IEEE division, then fp16(d), fp16(min).
Stock ggml multiplies by 1/d, rounds half up and stores d = 0 for a constant block. On bf16-valued activations (few
mantissa bits, so exact half-way points are common) the stock rule gives different bytes in 2-4% of blocks; with the
FORMAT rule `test_cachefmt.py` finds 0 differing bytes on random, heavy-tail and adversarial blocks (exact halves at
power-of-two and inexact steps, duplicate min / max, constant, zero, −0, fp16-subnormal and fp16-overflow ranges). The
weight quantizer (`quantize_row_q4_1_ref`, used by llama-quantize) is unchanged, so Q4_1 weight files are as upstream.

**Activation rounding points.** The release computes in `h.dtype` (bf16) and quantizes bf16 tensors: c = bf16(h W_a),
k_pre = bf16(h W_k), k^R = bf16(rope((h W_R)·s·w)) with the product in fp32, k_I = bf16(rope(bf16(h W_kI))), q_I likewise.
A 4-bit code turns any input difference into a whole-step flip, so the graph rounds at the same points
(`mallard_bf16`: cast to BF16 and back). It is on when the layer's weights are not F32 / F16 (the release's BF16
GGUF and its quants), off for the fp32 tiny parity models, whose reference runs in fp32; `LLAMA_MALLARD_ACT_BF16=0|1`
forces it.

**CUDA numerics.** Three changes, all to make the GPU compute what the CPU (and the reference) computes:
- `NVIDIA_TF32_OVERRIDE=0` now turns off TF32 everywhere: cuBLAS handles get `CUBLAS_DEFAULT_MATH` instead of
  `CUBLAS_TF32_TENSOR_OP_MATH`, and `mmf` (whose F32 kernel is TF32 MMA) declines F32. By default upstream ggml runs
  every F32 x F32 matmul with n_tokens ≥ 4 in TF32 (10-bit mantissa operands) and the 1-3-token ones (`mmvf`) in fp32.
  That is the first tiny CUDA smoke's "decode exact, prefill not": attn / exact prefill 0.21 max |Δlogit| vs decode
  1.8e-6. The indexer scores (4 heads, so n = 4) take `mmf` even in decode.
- Division in `binbcast` is `__fdiv_rn` (ggml-cuda compiles with `-use_fast_math`, whose `/` is approximate).
- RoPE angles: θ = p·base^(−2i/d) in double and `sincos` in double (fast-math's `powf` / `sinf` are off by up to
  ~1e-2 rad at p ≈ 32k).

## 2. Files

| file | change |
|---|---|
| `src/llama-arch.{h,cpp}` | `LLM_ARCH_MALLARD`; keys `attention.rope_group_count`, `attention.indexer.rope_dimension_count`, `attention.indexer.head_weight`; hybrid + rs-rollback lists |
| `src/llama-hparams.{h,cpp}` | `n_lora_kv_arr` (per-layer rank), `n_rope_groups`, `indexer_n_rot`; per-layer K/V head-size override and `no_v_cache` (used only on cache-private hparams copies) |
| `src/models/mallard.cpp`, `src/models/models.h` | hparams, tensors, graph; qwen35 graph helpers made `protected` plus a no-build ctor (`src/models/qwen35.cpp`) |
| `src/llama-model.cpp` | factory, rope type (NeoX), `create_memory` for the three-part cache |
| `src/llama-memory-hybrid{,-idx}.{h,cpp}` | optional private hparams for the attention cache; indexer cache types; K-only indexer cache |
| `src/llama-kv-cache.cpp` | K-only caches without the MLA convention; no K-shift or attention rotation for Mallard rows |
| `src/llama-context.cpp` | FA forced off; `-ctv` quantized types allowed without FA; graph node budget |
| `src/llama-quant.cpp` | Mallard's new tensors kept at Q8_0 (see Quantization) |
| `gguf-py/gguf/{constants,gguf_writer}.py`, `conversion/{qwen,__init__}.py` | `MODEL_ARCH.MALLARD`, keys, `MallardModel` converter |
| `tools/imatrix/imatrix.cpp` | do not dereference `src[0]` of source-less nodes (`arange`); it crashed on any graph that has one |
| `tools/mallard/` | `llama-mallard-logits` (logits at chosen positions, decode-vs-prefill tail, DSA top-k dump, cache-input capture `-cap`), `llama-mallard-cachefmt` + `test_cachefmt.py` (cache quantizers vs the reference packers, CPU / GPU), `parity_tiny.py`, `ud_recipe.py` |
| `src/models/mallard-fmt.h` | `mallard_fp8emu`, `mallard_bf16` (shared by the graph and `llama-mallard-cachefmt`) |
| `ggml/src/ggml-cpu/quants.c`, `ggml/src/ggml-cuda/cpy-utils.cuh` | q4_1 cache-write rounding = FORMAT.md §5.1 |
| `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/{ops.cpp,ops.h,ggml-cpu.c}`, `ggml/src/ggml-backend-meta.cpp` | ops `GGML_OP_MALLARD_INDEXER_TOPK`, `GGML_OP_MALLARD_SPARSE_ATTN` and their CPU references |
| `ggml/src/ggml-cuda/mallard.{cu,cuh}`, `ggml/src/ggml-cuda/ggml-cuda.cu` | CUDA kernels for both ops (indexer scores, multi-CTA radix top-k, sparse absorbed read + reduce), the k-norm chain kernel, and the decode fusions' graph matching |
| `ggml/src/ggml-cuda/cpy.{cu,cuh}`, `ggml/src/ggml-cuda/rope.{cu,cuh}` | fused f32 -> bf16 -> f32 cast pair; rope with the bf16 rounding folded in; the RoPE angle table |
| `ggml/src/ggml-cuda/{common.cuh,mmvq.cu}` | q8_1 activation reuse across mat-vec products |
| `tests/test-backend-ops.cpp` | `MALLARD_INDEXER_TOPK` (exact index-set match), `MALLARD_SPARSE_ATTN` cases, bf16 round trip (`CPY`), `ROPE_BF16_ROUND`, `ROPE_SHARED`, `MALLARD_KNORM` |
| `ggml/src/ggml-cuda/{common.cuh,mmf.cu,solve_tri.cu,binbcast.cu,rope.cu}` | `NVIDIA_TF32_OVERRIDE=0` honoured by cuBLAS and mmf; IEEE division; double-precision RoPE angles |

## 3. Parity

`tools/mallard/parity_tiny.py` builds the release's own tiny test model with `tests/test_parity_tiny.py`'s builders:

- 12 layers, full attention at 3 / 7 / 11, ranks 64 / 96 / 32;
- 8 heads / 4 groups, head_dim 128, rope 32;
- indexer 4 × 64, k_tiny = 24;
- the real Qwen3.5 vocabulary.

It exports the model with `export_mallard.py`, converts it with `convert_hf_to_gguf.py` (F32 and F16) and compares
llama.cpp's logits against `AutoModelForCausalLM(..., trust_remote_code=True)` in fp32. Each comparison covers:

- T = 20 (< k) and T = 160 (> k);
- one-shot prefill, chunked prefill (7 / 48) and token-by-token decode.

```
python tools/mallard/parity_tiny.py --release <Mallard release dir> --tok <Qwen3.5 tokenizer dir> \
    --work <scratch dir> --json parity.json            # exit 0 = gate passed
```

Cache modes:

- **exact:** fp32 cache on both sides.
- **q4:** q4_1 latent, fp32 indexer keys.
- **default:** each side's shipped formats.
- **fp8:** the reference as shipped vs llama.cpp's q4_1 latent + `fp8emu` indexer keys.

Model variants:

- **attn:** every GDN `out_proj` is zeroed, which isolates the converted attention from upstream GDN numerics.
- **full:** the model as exported.

The gate is on the `attn` variant: max |Δlogit| ≤ 1e-4 and top-1 = 1.0 with the `exact` cache, mean KL ≤ 1e-4 with
the `fp8` cache. The fp8 top-1 term was dropped after the first H100 run of this tree: the reference against itself,
with 1e-5 relative noise on its MLP outputs, gives top-1 0.96-0.99 at max |Δ| 0.18-0.39 and KL 1.6-5e-5. The CUDA run
was 0.956, 0.127 and 1.5e-5. The fp8 bar was max |Δlogit| ≤ 1e-3 until the q4_1 cache took FORMAT.md's rounding.
Any q4 path turns fp32 noise into whole-step code flips when a value lands within ~1e-6 of a half-way point, and
the token-by-token decode then hit one: layer 7, position 90, 1.9e-6 steps from the tie. It moved decode from 6e-5
to 0.16 max |Δlogit| at a mean KL of 4e-6; the reference's own decode vs prefill differs by 7e-3 from the same
mechanism. A max-|Δ| bar on a q4 path is a coin flip, and the KL bar still sits 18x under the `default` rows
(q8_0 vs FP8 keys, 1.8e-3).

| model | cache | T | runs (prefill / chunked / decode) | max \|Δlogit\| | mean KL | top-1 |
|---|---|---|---|---|---|---|
| floor: tiny **Qwen3.5 base**, upstream `qwen35` | - | 160 | prefill | 1.5e-3 | 2.4e-8 | 0.994 |
| attn | exact | 20 | all | ≤ 1.8e-6 | ≤ 4.8e-14 | 1.000 |
| attn | exact | 160 | all | ≤ 2.0e-6 | ≤ 4.6e-14 | 1.000 |
| attn | q4 | 160 | all | ≤ 2.0e-4 | ≤ 9.0e-11 | 1.000 |
| attn | default | 160 | all | 0.92 | 1.8e-3 | 0.63 |
| attn | fp8 | 160 | prefill / chunked | ≤ 1.9e-4 | ≤ 8.6e-11 | 1.000 |
| attn | fp8 | 160 | decode (one q4 code flip, see above) | 0.16 | 4.0e-6 | 1.000 |
| full | exact (F32 GGUF) | 20 | all | 2.1e-3 | 5.5e-8 | 1.000 |
| full | exact (F16 GGUF) | 20 | all | ≤ 6.0e-3 | ≤ 4.1e-7 | ≥ 0.95 |
| full | exact (F32 GGUF) | 160 | all | 0.58 | 1.4e-4 | 0.925 |
| full | q4 | 20 | all | 4.2e-2 | 2.2e-5 | 1.000 |
| full | q4 | 160 | all | 0.43 | 4.1e-4 | 0.76 |
| full | default | 160 | all | 0.78 | 2.1e-3 | 0.57 |
| full | fp8 | 160 | all | 0.39 | 4.9e-4 | 0.76 |

Logit std on this model is 0.23.

How to read the table:

- With the GDN layers out, the MLA latent read and the DSA selection match the reference to fp32 noise: 2e-6, in
  prefill and decode, below and above k. With q4_1 the remaining 2e-4 comes from half-way rounding flips.
- The upstream `qwen35` GDN path differs from transformers' torch fallback by about 1.5e-3 on this tiny model. The
  unconverted base shows the same gap. In the full model, that noise flips near-tie top-k selections (relative score
  gaps of 1e-4 at the k-th key). Prefill and decode on each side agree with each other, and the reference agrees with
  itself to 2e-6.
- In the `full` / `q4` rows, the same 2e-3 of upstream noise moves the latent across q4_1 rounding boundaries (one
  code step is a sixteenth of the block range), so it grows to 4e-2 even below k. With the GDN layers out, the same
  q4 cache matches to 1e-6.
- In `default` mode, q8_0 vs FP8 keys change near-tie selections. Relative to the tiny model's near-flat logits this
  is large; FORMAT.md §8 calibrates the same tie effect at 13 points of top-1 on this tiny card. With the emulated FP8
  keys (`fp8`), the attn variant matches as closely as the q4 row: the same selections as the reference.

### 3.1 Real-model parity (9B, H100)

The 9B run is the release tree's GGUF build job with `mallard_gguf_parity.py`.

**Inputs:**
- held-out rows of 8k and 32k tokens, plus short chat prompts;
- logits at 1,024 evenly spaced positions per row, plus the last 64, which are also decoded token by token;
- the DSA top-k sets at 16 positions per row, in every converted layer.

**Runs**, each compared against its HF reference:

| llama.cpp run | compared with |
|---|---|
| `fp8emu` | the release as shipped |
| `q8` (defaults) | the release as shipped |
| `exact` | the release with an fp32 cache |
| upstream `qwen35` BF16 GGUF (the floor) | HF Qwen3.5-9B |

**Bars**, registered in the script header before the run. They apply per set, over all positions and over positions
≥ 4096:
- **G1, port exactness.** `fp8emu` KL ≤ 2·max(floor KL, 1e-4), and top-1 ≥ the floor's − 0.5 pp.
- **G3, decode.** Decode vs prefill KL ≤ 2× the floor's decode vs prefill, and top-1 within 0.5 pp of it.
- **G2, the default decision.** `q8` KL ≤ 2× `fp8emu` KL, and top-1 within 0.5 pp of `fp8emu`. If this passes, q8_0
  stays the default; if it misses, the format is revisited with a 1-byte FP8 type.
- **Diagnostic.** The `exact` row against the G1 bar separates cache rounding from port error. It also confirms or
  refutes the tiny-model reading that the full-model gap is upstream GDN numerics.

## 4. Converting, quantizing, running

```sh
# convert (BF16 keeps the release's bf16 weights bit-exact; F16 / F32 also work)
python convert_hf_to_gguf.py /path/to/Obit-Mallard-1.0-9B --outtype bf16 --outfile Obit-Mallard-1.0-9B-BF16.gguf

# plain quants (Mallard rules apply: new tensors at Q8_0)
llama-quantize Obit-Mallard-1.0-9B-BF16.gguf Obit-Mallard-1.0-9B-Q8_0.gguf Q8_0
llama-quantize --imatrix imatrix-merged.gguf Obit-Mallard-1.0-9B-BF16.gguf Obit-Mallard-1.0-9B-Q4_K_M.gguf Q4_K_M

# Unsloth Dynamic 3.1 quants (section 5)
llama-quantize --imatrix imatrix-merged.gguf --tensor-type-file recipes/UD-Q4_K_XL/tensor-types.txt \
    Obit-Mallard-1.0-9B-BF16.gguf Obit-Mallard-1.0-9B-UD-Q4_K_XL.gguf Q4_K_M

# run (FA is off for this arch; -ctk / -ctv default to the q4_1 latent / q8_0 indexer keys)
llama-completion -m Obit-Mallard-1.0-9B-UD-Q4_K_XL.gguf -c 131072 -ub 128 -ngl 99 -p "..."
```

Use `-ub` 64-256 for long contexts (see Gaps: the explicit-score path holds n_kv × n_ubatch × H fp32 scores per
layer). Context shift is not supported (`get_can_shift` = false); this matches Qwen3.5's recurrent layers.

## 5. Quantization

### 5.1 Built-in rules (`src/llama-quant.cpp`)

At every quantized ftype, `llama-quantize` keeps these tensors at **Q8_0**:

- `attn_kv_a_mqa` (the latent and rope-key projection);
- `attn_k_b` / `attn_v_b` (the per-group up-projections);
- `attn_k` (whose per-group RMS gives the key scale);
- `indexer.*`.

The reasons:

- They feed the 4-bit cache and the top-k selection directly, so errors there act on every later token.
- They are about 1.5% of the weights (9B: about 110 M parameters), so Q8_0 instead of ~4.5 bits costs about 55 MB.
- `attn_k_b` has 192 columns, which K-quants cannot hold (256-blocks).

`--tensor-type` overrides take precedence, and `--pure` disables the rules.

### 5.2 Unsloth Dynamic 3.1 recipes (`tools/mallard/ud_recipe.py`)

The per-tensor layouts are **Unsloth Dynamic 3.1** (Unsloth, https://unsloth.ai), read from `unsloth/Qwen3.8-27B-GGUF`.
The older Unsloth Dynamic layouts in `unsloth/Qwen3.5-9B-GGUF` are used for comparison. All credit for the
recipes goes to Unsloth; this tool only reads and maps them. File names keep the `UD-` prefix
(e.g. `Obit-Mallard-1.0-9B-UD-Q4_K_XL.gguf`).

```sh
# 1. layouts from the GGUF headers: HTTP Range requests, header bytes only (~12 MB per file), no token
python tools/mallard/ud_recipe.py fetch --repo unsloth/Qwen3.8-27B-GGUF --cache ud-cache --pattern '*UD-*'
python tools/mallard/ud_recipe.py fetch --repo unsloth/Qwen3.5-9B-GGUF  --cache ud-cache --pattern '*UD-*'

# 2. map onto Mallard (a BF16 GGUF, or the release config.json before converting)
python tools/mallard/ud_recipe.py plan --mallard Obit-Mallard-1.0-9B-BF16.gguf --cache ud-cache \
    --source unsloth/Qwen3.8-27B-GGUF --compare unsloth/Qwen3.5-9B-GGUF --name Obit-Mallard-1.0-9B --out recipes
#    -> recipes/<QUANT>/{tensor-types.txt, plan.tsv, quantize.sh}, recipes/summary.json

# 3. imatrix (see 5.3)
python tools/mallard/ud_recipe.py merge-imatrix --unsloth imatrix_unsloth.gguf [--mallard imatrix-mallard.gguf] \
    --mallard-gguf Obit-Mallard-1.0-9B-BF16.gguf -o imatrix-merged.gguf
```

Mapping rules:

- **Tensors Mallard shares with Qwen3.5** take Unsloth's type for the same tensor at the same relative depth. Layer
  L of an n-layer Mallard maps to the source layer of the same kind (GDN or full attention) with the nearest
  L_s / (n_s − 1).
  - For Mallard-27B from the 27B source the mapping is the identity.
  - For the 9B, the V3.1 27B pattern is resampled to 32 layers.
  - The healed `attn_q` / `attn_output` and `attn_k` count as shared, since they have the same role.
- **New tensors** (`attn_kv_a_mqa`, `attn_k_b`, `attn_v_b`, `indexer.*`) take the highest type Unsloth gives that
  layer's attention q / k / v / output, and at least `--new-floor` (default Q8_0, matching 5.1).
- A type whose block size does not divide a tensor's columns moves up to a compatible 32-block type.

**9B with V3.1 vs the old 9B layout.** On the 266 tensors both cover, est. GiB counts all tensors and the old 9B
layout is Qwen3.5's own file without its MTP block:

| quant | est. GiB (Mallard-9B, V3.1 mapped) | old Qwen3.5-9B UD file | same / higher / lower |
|---|---|---|---|
| UD-IQ2_XXS | 2.38 | 2.96 | 123 / 39 / 104 |
| UD-IQ3_XXS | 3.40 | 3.73 | 79 / 67 / 120 |
| UD-Q2_K_XL | 3.14 | 3.83 | 98 / 53 / 115 |
| UD-Q3_K_XL | 4.12 | 4.70 | 52 / 50 / 164 |
| UD-Q4_K_XL | 5.48 | 5.55 | 82 / 51 / 133 |
| UD-Q5_K_XL | 6.66 | 6.27 | 104 / 52 / 110 |
| UD-Q6_K_XL | 7.77 | 8.15 | 119 / 43 / 104 |
| UD-Q8_K_XL | 10.10 | 12.07 | 137 / 17 / 112 |

How V3.1 differs from the old 9B layout:

- **Attention:** full-attention `attn_k` / `attn_output` get more bits at every level.
- **GDN:** `ssm_out` gets fewer bits (old 9B Q8_0 or F16; V3.1 Q5_K-Q6_K at Q4-Q5), and `ssm_alpha` / `ssm_beta` go
  from F16 to Q8_0.
- **FFN:** layers vary by depth instead of being uniform.
- **Low bits:** at the 2- and 3-bit levels V3.1 is markedly more aggressive (IQ1_S / IQ2_XXS FFNs), because the 27B
  tolerates that. Carrying it to a 9B by relative depth is the largest risk in this recipe; see open questions.
- **Alternative:** `--source unsloth/Qwen3.5-9B-GGUF` uses the old 9B layout as is.

### 5.3 imatrix

`merge-imatrix` builds one imatrix from two sources:

- **Unsloth's file** supplies the shared tensors: `imatrix_unsloth.gguf` in the 27B repo, `imatrix_unsloth.gguf_file`
  in the 9B repo; both are about 5-14 MB.
- **Mallard's own file**, when given, supplies the rest. Without it:
  - `attn_kv_a_mqa` and `indexer.*` borrow their layer's `attn_k` entry, since they read the same input h.
  - `attn_k_b` / `attn_v_b` have no entry, which is fine at Q8_0.
  - Unsloth's files have no `output.weight` entry.

The Mallard imatrix needs a GPU (for the owner to run):

```sh
llama-imatrix -m Obit-Mallard-1.0-9B-BF16.gguf -f calibration_datav3.txt -o imatrix-mallard.gguf -ngl 99 -c 8192 -ub 512
# calibration: bartowski calibration_datav3.txt or tristandruyen calibration_data_v5_rc.txt
# -c must exceed index_topk (4096) or the indexer never runs and indexer.* get no entry
```

Add `--prefer-mallard-attn` to also take the healed layers' `attn_q` / `attn_k` / `attn_output` from the Mallard
imatrix.

## 6. CUDA (A40, sm_86)

```sh
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF
cmake --build build-cuda -j 16 --target llama-completion llama-server llama-bench llama-perplexity \
      llama-imatrix llama-quantize llama-mallard-logits
# GPU logits for parity: llama-mallard-logits -m M.gguf -i tokens.i32 -o logits.f32 -c <chunk> -ngl 99
#   [-p positions.i32] [-d N -od decode.f32] [-k topk.i32 -kp positions.i32] [-ix fp8emu] [-fa on|off|auto]
#   [-cap cap.bin -cp positions.i32]   cache-write inputs per converted layer at those positions: records
#                                      [int32 kind, layer, pos, n] + n f32; kind 0 k_row = [c | k^R], 1 s, 2 k_I before
#                                      fp8emu, 3 k_I as cached
# (raw int32 tokens in, raw f32 [n_tokens, n_vocab] out; -c 1 = token-by-token decode)
# exact fp32 matmuls (no TF32): NVIDIA_TF32_OVERRIDE=0
# cache quantizers vs the reference: python tools/mallard/test_cachefmt.py --bin build-cuda/bin --release <release> --dev gpu
```

Apart from the two fused Mallard ops (§1.2, used for decode and prefill), the graph uses stock ggml ops. Where the
device holding the cache cannot run the fused ops, the graph builds the stock-op chains. Switches (§1.2):

- `LLAMA_MALLARD_FUSED_INDEXER=0` / `LLAMA_MALLARD_FUSED_ATTN=0`: use the stock-op chains in decode.
- `LLAMA_MALLARD_FUSED_PREFILL=0`: use the blocked prefill instead of the fused prefill ops.
- `GGML_CUDA_MALLARD_ATTN_PREFILL` (default 1): the prefill read; 1 = v16 where it serves, else v9; 9 = v9 only;
  0 = the decode kernel.
- `GGML_CUDA_MALLARD_IX_TC=0`: SIMT indexer scores for prompt-sized ubatches (default: tensor cores).
- `GGML_CUDA_MALLARD_IX_SCORE_MB` (default 256): the indexer's f32 score buffer per chunk of rows.
- `GGML_CUDA_MALLARD_ATTN_PRECISE`, `GGML_CUDA_MALLARD_ATTN_F16`, `GGML_CUDA_MALLARD_TOPK_COOP`,
  `GGML_CUDA_MALLARD_TOPK_CPR`, `GGML_CUDA_MALLARD_ATTN_MIN_KEYS`: the decode kernels (§1.2).
- `GGML_CUDA_MALLARD_FUSE=0`: turn off the small-kernel fusions.

On the CUDA backend (`ggml_backend_cuda_supports_op`):

| op | CUDA |
|---|---|
| mul_mat with 3-D broadcast weights (`attn_k_b`, `attn_v_b`), soft_max_ext with broadcast mask, rope (NeoX), mean, exp / log, concat, repeat, set_rows to q4_1 / q8_0 / f32, cpy q4_1 / q8_0 → f32, fill, arange, step, relu, sigmoid | supported |
| `top_k` over n_kv | supported with CUB (`GGML_CUDA_USE_CUB`, CUDA ≥ 11.7, the default); without CUB only n_kv ≤ 1024 |
| cpy q4_1 → f32 of the strided rope-key view (not contiguous across rows) | supported by the type check, **unverified on device** |
| `ggml_lightning_indexer` (fused DSA scores) | **not used**: the CUDA kernel needs 32 or 64 indexer heads; Mallard has 4 |
| get_rows from q4_1 (decode gather) | supported |
| `ggml_mallard_indexer_topk` (q8_0 / f16 / f32 indexer keys), `ggml_mallard_sparse_attn` (q4_1 latent rows) | supported (`ggml-cuda/mallard.cu`; prompt-sized ubatches in `ggml-cuda/mallard-prefill.cu`) |

Speed. These are A40 numbers: 9B UD-Q4_K_XL (5.48 GiB), llama-bench `-ngl 99`, nvcc 12.6
with gcc 11, sm_86. The depth rows use `-ub 256 -d <depth>`. Gather is on by default
(`LLAMA_MALLARD_DECODE_GATHER=1`).

| test | whole-cache decode (5e0a94b) | decode gather (8d199e1) |
|---|---|---|
| pp512 | 3,504 | 3,489 ± 312 |
| tg128 | 82.1 | 82.1 |
| pp512 @ d8192 | | 1,771 |
| tg128 @ d8192 | | 49.0 |
| pp512 @ d32768 | 567 | 567 (prefill is the whole-cache read in both) |
| tg128 @ d32768 | 8.84 | 39.8 (gather off: 8.83) |
| pp512 @ d131072 | | 158 |
| tg128 @ d131072 | | 23.0 |

The same build, run as a user would (download the GGUF, then llama-completion and llama-server), works end to end:
llama-completion gives 81.6 tok/s eval, and llama-server answers a /v1/chat/completions request at 77.9 tok/s.

With the fused decode ops (§1.2) tg128 is 82.5 / 80.7 / 75.4 tok/s at d8192 / d32768 / d131072 (`-ub 512`); the
current numbers for both models are in [Performance](#performance).

The release's HF reference with its own gather gets about 12 tok/s at 16k-64k. Long-context prefill uses the fused
prefill ops (§1.2, "Fused prefill ops").

### 6.1 Speculative decoding with Qwen's MTP head

Mallard keeps Qwen's trunk and final norm, so the base model's own multi-token-prediction (MTP) head drafts for it
unchanged. The head is a separate qwen35 GGUF (`convert_hf_to_gguf.py --mtp` on the stock checkpoint):

- 9B: `mtp-Qwen3.5-9B-Q8_0.gguf` in the 9B release repo (Qwen3.5-9B's head, 2.4 GB);
- 27B: `mtp-Qwen3.8-27B-Q8_0.gguf` from ggml-org/Qwen3.8-27B-GGUF (3.2 GB).

The graph emits `t_h_nextn` (the post-norm hidden state) for every output row, which the draft context reads
(`--spec-type draft-mtp`). Usage: add `-md <mtp gguf> -ngld 99 --spec-type draft-mtp --spec-draft-n-max N` to
llama-server, llama-cli or llama-speculative-simple.

A40, UD-Q4_K_XL target, Q8_0 head, greedy, 9 prompts (3 code, 3 prose, 3 tool-call turns, 512 new tokens; kit in
`tools/mallard/spec/`). Stock Qwen with the same head, same quant family, is the floor:

| model | no spec | best n_max | with spec | speedup | draft accept | stock Qwen: no spec / spec / accept |
|---|---|---|---|---|---|---|
| 9B | 79.2 tok/s | 2 | 105.1 tok/s | 1.33x | 65% | 86.4 / 110.4 (1.28x) / 65% |
| 27B | 27.1 tok/s | 3 | 48.8 tok/s | 1.80x | 58% | 29.7 / 52.7 (1.77x) / 63% |

- The head transfers: acceptance on Mallard is within 5 points of stock Qwen's, so no retraining was needed.
- llama-server, one code request (no thinking, temperature 0, 400 tokens max): 9B 78.5 -> 131.9 tok/s at n_max 2
  (accept 93%, text identical to the run without the draft); 27B 27.8 -> 65.9 tok/s at n_max 3 (accept 91%).
- Longer drafts lose on these cards: 9B n_max 5 / 7 give 1.12x / 0.91x; 27B n_max 5 / 7 give 1.65x / 1.36x.
  `--spec-draft-p-min` (0.5-0.8) raised acceptance but lowered speed in every arm. Tool-call turns accept the most
  (2.2x on the 9B at n_max 7 on an H100, BF16).
- Greedy text with speculation is not always identical to greedy text without it: verifying N tokens in one batch
  uses a different matmul path than single-token decode, and Q4 weights turn that into near-tie flips. Stock Qwen does
  the same (6 of 9 prompts differ at n_max 2), so it is a llama.cpp batched-verify property, not a Mallard cache bug.

## 7. Gaps and open questions

1. **Long-context memory and speed.** The read is an explicit-score absorbed MLA.
   - Per layer it materializes:
     - the dequantized latent c (n_kv × r × 4 B) and its transpose;
     - scores kq (n_kv × n_ubatch × H × 4 B);
     - the indexer scores (n_kv × 4 × n_ubatch × 4 B).
   - At 131k context with -ub 512 on the 9B, kq alone is 4.3 GB. With -ub 128 it is about 1.1 GB, plus 1.1 GB for c
     and its transpose.
   - The whole-cache decode re-dequantized the whole latent each token, roughly 2 GB of traffic per layer at 262k.
   - Fixes, in priority order:
     - **(a) Decode gather: done** (e09608cb6, §1.2). tg128 on the A40 at d32768 went from 8.84 to 39.8 tok/s, and is
       23.0 at d131072 (§6). Parity against the whole-cache decode (9B UD-Q4_K_XL, A40):
       - Prefill arms are bit-identical.
       - One decode step after an identical 256-chunk prefill, 8 depths from 4.5k to 32k: KL mean 2.1e-4, top-1 8/8.
         5 of 8 depths are bit-identical; 32k gives 2.7e-6.
       - Exact f32 cache, 8k: step 0 is bit-identical.
       - Over 256 sequential decode steps the two reads drift apart as any two fp orderings do: 8k KL 3.6e-3 /
         top-1 98.8% (exact cache 8.2e-4 / 97.3%). This is the same size as each arm's own decode vs prefill (6.7e-3 /
         6.9e-3), and at 32k it is dominated by item 9.
       - Against the HF release's prefill, the gathered decode is as close as the whole-cache one: steps
         128-256 at 32k give KL 1.6e-2 for both, the Q4-weights level.
     - **(b) Prefill:** query sub-blocking, or an un-absorbed K/V rebuild into flash attention (~1-2 days).
     - **(c) Fused indexer and sparse read: done** (§1.2 "Fused decode ops"; speed in §6).
2. **FP8 indexer keys.** The emulation exists as an opt-in parity mode (`fp8emu`, §1.3). If the real-model G2 rule
   fails, the fix is a 1-byte GGML FP8 E4M3 type (row = 128 codes + fp16 σ = 130 B), which needs set_rows and
   cpy-to-f32 on CPU and CUDA: about 1-2 days.
3. **Real-model parity.** The first 9B run (§3.1) missed G1 (fp8emu KL 1.6e-3 / 2.7e-3 at 8k / 32k vs a 5.6e-4 bar)
   and G3 marginally. The gap was present below k and on chat rows too, so it sat in the q4_1 latent path: the stock
   q4_1 rounding, fp32 vs bf16 inputs to the quantizers, and TF32. All three are addressed (§1.3), with
   `mallard_gguf_parity.py` diagnostics (cache-input capture, the TF32-off arms, worst positions) to measure what
   remains. Some residual gap is expected to be intrinsic: a 4-bit code amplifies floor-level engine noise wherever a
   value sits near a half-way point.
4. **Multi-sequence / unified KV.** Stream views are wired but untested beyond n_seq = 1 and llama-imatrix's
   16-sequence batches. Two consequences:
   - The tie-break uses the cell index, which equals key order only for a sequence written in order.
   - With several sequences sharing a cache, ties at exactly zero may go to the lowest cell instead.
5. **Context shift / K-shift** is disabled (rope keys are packed inside a quantized row). Session save and restore
   uses the generic K/V paths and is untested.
6. **Upstream `qwen35` GDN numerics.** These differ from transformers by about 1.5e-3 logits on the tiny model, the
   floor row. This is not Mallard-specific, but it bounds the full-model CPU parity.
7. **UD recipe at low bits for the 9B.** The V3.1 27B pattern makes 9B 2- and 3-bit files 15-20% smaller than
   Unsloth's own 9B ones. Decide, by measuring KL against BF16 on the 9B, between:
   - V3.1 mapped by depth;
   - the old 9B layout;
   - V3.1 shifted up one level.
8. **MTP:** the release ships no MTP layer of its own; Qwen's head drafts for it as a separate GGUF (§6.1).
9. **Copy-region sensitivity (a model property, not a port bug).** Some long-context positions are hypersensitive to
   engine noise, in the release as much as here. Test row: the last 256 tokens of a 32,768-token stream of llama.cpp
   docs and source. In steps 32-128 the text copies a line from about 100 tokens back. Numbers are KL vs the HF
   release's 256-chunk prefill (R_pf) by decode-step window (A40; llama.cpp = 9B UD-Q4_K_XL):

   | arm | [0,32) | [32,128) | [128,256) | mean |
   |---|---|---|---|---|
   | HF prefill, 128-chunk (only the chunk size changes) | 0.78 | 0.69 | 3.3e-3 | 0.36 |
   | HF decode, the release's gathered T == 1 read | 0.053 | 0.52 | 9.9e-4 | 0.20 |
   | HF decode, `mallard_reference_decode=True` | 0.047 | 0.35 | 8.7e-4 | 0.14 |
   | llama.cpp prefill | 0.61 | 1.91 | 1.7e-2 | 0.80 |
   | llama.cpp decode, gather | 0.76 | 1.91 | 1.6e-2 | 0.82 |
   | llama.cpp decode, whole-cache read | 0.76 | 1.98 | 1.6e-2 | 0.85 |

   - The release swings by KL 0.36 from a prefill chunk change alone.
   - The same protocol on a stock qwen35 hybrid (Qwen3.8-27B UD-Q4_K_XL, dense attention) shows no burst: llama.cpp
     decode vs prefill is 5.5e-4 at 32k, top-1 1.000.
   - The burst is there with an exact f32 cache (0.35) and with TF32 off (0.51), so neither the q4_1 cache nor TF32
     causes it. The likely cause is the DSA top-k selection: in a sensitive state, a near-threshold key moving in or out
     of the top 4096 changes the copy source.
   - Outside such windows all arms are at their usual levels.
   - The release's long-context quality evaluations (RULER, LongBench) are unaffected as measured.
   - What it means in practice: decode-vs-prefill or engine-vs-engine logit checks at long context need several rows
     and a per-window view. A single 32k row can read KL 0.4 with nothing wrong.
   - The `llama-perplexity` 99.9% KLD at 32k is trajectory-sensitive for the same reason. Turning TF32 on or off in
     unrelated ops (`NVIDIA_TF32_OVERRIDE=0`) moves it by about 20% for the same build. Gates on it therefore compare
     an arm against a floor measured in the same run against the same base, not against a fixed number.

10. **Sparse read: dequantising (v1, the one shipped) vs factorised (v2, removed) at 131k.** v2 entered the MMAs with
    the q4_1 codes as exact f16 integers and applied the block scale and offset around the products; it was dropped
    because its P d operand could overflow f16 for block scales above 16, and it bought little. Measured on 32 decode
    rows of a 131,080-token stream of llama.cpp docs and source: 8 rows each after 8k, 32k, 64k and 131k, one decode
    step each, KL vs the stock-op read (fused indexer, chunk 512) of the same build. Floors are the stock read against itself with one thing changed (A40, 9B UD-Q4_K_XL):

    | arm | mean | median | p90 | top-2 rows' share of the mean | mean without them |
    |---|---|---|---|---|---|
    | floor: prefill chunk 256 | 0.726 | 4.6e-3 | 1.42 | 75% | 0.19 |
    | floor: TF32 off | 0.260 | 5.7e-3 | 0.270 | 89% | 0.031 |
    | v1 (shipped) | 0.100 | 2.8e-3 | 0.012 | 92% | 8.8e-3 |
    | v2 | 0.485 | 3.0e-3 | 0.771 | 85% | 0.075 |

    - The means come from 2-3 hypersensitive rows just after 32,768 (item 9): on one copy row v2 reads 6.73 and the
      floors 3.87 / 5.63, while v1 reads 1.5e-3. Next-token agreement with the reference over the 32 rows: v1 46.9%
      (= the reference), v2 and both floors 40.6%.
    - The read's own error is the same for both: at the first attention layer, where every arm sees identical inputs,
      o_lat vs an fp64 P . c is 7.9e-7 (v1) and 8.9e-7 (v2) relative L2 on all 32 rows, peaked rows included.
    - Passcode retrieval at 64k and 100k (three depths each): v1, v2 and the stock read all 6/6 per size.
    - v2 is +0.9 to +1.3% on tg128 (8k / 32k / 131k: 83.67 / 81.57 / 75.08 vs v1 82.58 / 80.68 / 74.44 tok/s,
      same build and run). That does not pay for v2's wider spread off the sensitive rows (p90, mean without the top
      two), so v1 is the read.

### FORMAT.md vs the repo math (noted while porting)

- **Byte total:** 6,288 B/token, because s is fp32; the brief's 6,224 counted s at bf16. llama.cpp's default is
  6,336 because the indexer keys are q8_0.
- **q4_1 nibble order:** FORMAT.md uses ggml's (j, j+16). The repo's `scripts/kv_mla/quant.py` packs adjacent pairs.
  The values are identical, but the byte layouts are not.
- **q4_1 rounding:** stock ggml rounds half up through 1/d, while FORMAT.md rounds half to even through division (§5.1
  acknowledges this), and constant blocks get d = 0 in ggml and 1 in FORMAT.md. The cache writes now follow FORMAT.md
  (§1.3); weight quantization keeps ggml's rule.
- **Ties:** FORMAT.md breaks ties toward the lowest key index, while the reference's eager arm uses `torch.topk`.
  This port follows FORMAT.md exactly for ReLU-zero ties; exact positive ties are not tie-broken (measure-zero in
  fp32).
