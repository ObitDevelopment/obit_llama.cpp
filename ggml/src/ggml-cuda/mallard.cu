// Obit Mallard decode kernels.
//
// GGML_OP_MALLARD_INDEXER_TOPK: the DSA lightning-indexer score of every cached key for a few query rows, read straight
// from the q8_0 (or f32 / f16) indexer key cache, then a radix top-k select per row.
//   score kernel  one thread per (key, head) (q8_0). A CTA stages its keys' records with 16-B loads into padded shared
//                 memory and scores them for every query row (four rows per pass), so the rows of a small batch
//                 (speculative verify) share one read of the cache. Per (row, head, key) the dot is an fp32 fma chain over the d
//                 lanes in order with k = fp16(d_b) * code (exact in fp32), then the ReLU'd heads are summed in head
//                 order and the mask is added. The CPU op does the same operations in the same order: same bits.
//   top-k kernel  a row is split over co-resident CTAs (cooperative launch) that meet at barriers in global memory:
//                 three 11/11/10-bit histogram passes over the order keys find the k-th value v_k exactly, then every
//                 CTA emits its keys above v_k plus the first (lowest-cell) keys equal to v_k, in cell order. -0.0 is
//                 mapped to +0.0 first, so equal scores have equal keys.
//
// GGML_OP_MALLARD_SPARSE_ATTN: the absorbed MLA read over the k selected cells of each query row. One CTA per (split,
// row), 8 warps, 32-key tiles: the raw q4_1 rows [c | k_rope] are gathered with cp.async (two tiles in flight), the
// latent is dequantised straight into MMA fragments (keys as M for the scores, the latent as M for o~ += c^T P; f16
// hi/lo pairs for near-fp32 products), the rope term in fp32 from the staged codes, an fp32 online softmax per head;
// split partials are merged by a second kernel.

#include "mallard.cuh"
#include "convert.cuh"

#include <climits>
#include <cstdlib>

// ================================================================================================ indexer score

static constexpr int MIX_KW   = 128; // threads per score CTA (q8_0: MIX_KW / H keys, else MIX_KW keys)
static constexpr int MIX_ROWS = 4;   // query rows per pass

// byte `o` (compile-time) of a record held as 32-bit words
template <int N>
static __device__ __forceinline__ uint32_t mix_byte(const uint32_t (&x)[N], const int o) {
    return (x[o >> 2] >> (8*(o & 3))) & 0xffu;
}

// int8 code (as its byte u) -> float, exact: 2^23 + (u ^ 0x80) - (2^23 + 128)
static __device__ __forceinline__ float mix_i8(const uint32_t u) {
    return __fsub_rn(__uint_as_float(0x4B000000u | (u ^ 0x80u)), 8388736.0f);
}

static __device__ __forceinline__ float mix_mask(const char * mask, const int64_t m_nb1, const int mask_f16,
                                                 const int row, const int key) {
    const char * p = mask + row*m_nb1;
    return mask_f16 ? __half2float(reinterpret_cast<const half *>(p)[key]) : reinterpret_cast<const float *>(p)[key];
}

// the top-k kernel's workspace must be zero at its launch; the score kernel that runs just before it clears it (one
// memset node less per op)
static __device__ __forceinline__ void mix_zero_ws(unsigned * ws, const int n) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        ws[i] = 0u;
    }
}

// stage this pass's query rows [rp, rp + nr) as fp32 [nr][H][D]
template <int H>
static __device__ __forceinline__ void mix_stage_q(float * s_q, const char * q, const int64_t q_nb1, const int64_t q_nb2,
                                                   const int D, const int rp, const int nr) {
    for (int e = threadIdx.x; e < nr*H*D; e += blockDim.x) {
        const int rr = e / (H*D);
        const int h  = (e - rr*H*D) / D;
        const int i  = e - rr*H*D - h*D;
        s_q[e] = reinterpret_cast<const float *>(q + (rp + rr)*q_nb2 + h*q_nb1)[i];
    }
}

// one (key, head) chain per thread: acc[rr] = sum_i q[rr][i] * k[i] in lane order, k = fp16(d_b) * code
template <int D, int NR>
static __device__ __forceinline__ void mix_dot1_q8_0(const uint32_t * __restrict__ w, const float * __restrict__ s_qh,
                                                     const int q_rs, float (&acc)[NR]) {
    constexpr int RW = D/32*34/4;
    uint32_t x[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        x[i] = w[i];
    }
#pragma unroll
    for (int b = 0; b < D/32; ++b) {
        const int o = b*34;
        const uint32_t dbits = mix_byte(x, o) | (mix_byte(x, o + 1) << 8);
        const float dd = __half2float(__ushort_as_half((unsigned short) dbits));
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            float kf[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                kf[jj] = __fmul_rn(mix_i8(mix_byte(x, o + 2 + j + jj)), dd);
            }
            const int i = b*32 + j;
#pragma unroll
            for (int rr = 0; rr < NR; ++rr) {
                const float4 qv = *reinterpret_cast<const float4 *>(s_qh + rr*q_rs + i);
                float a = acc[rr];
                a = __fmaf_rn(qv.x, kf[0], a);
                a = __fmaf_rn(qv.y, kf[1], a);
                a = __fmaf_rn(qv.z, kf[2], a);
                a = __fmaf_rn(qv.w, kf[3], a);
                acc[rr] = a;
            }
        }
    }
}

// the ReLU'd heads of a key (H consecutive lanes) summed in head order, plus the mask, stored by the head-0 lane
template <int H, int NR>
static __device__ __forceinline__ void mix_store1(const float (&acc)[NR], const int nr, const int hk, const bool valid,
                                                  const int rp, const int key, const int n_kv, const char * mask,
                                                  const int64_t m_nb1, const int mask_f16, float * __restrict__ scores) {
    const int lane0 = (threadIdx.x & 31) & ~(H - 1);
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        if (rr < nr) {
            const float v = acc[rr] > 0.0f ? acc[rr] : 0.0f;
            float I = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                I = __fadd_rn(I, __shfl_sync(0xffffffffu, v, lane0 + h));
            }
            if (hk == 0 && valid) {
                I = __fadd_rn(I, mix_mask(mask, m_nb1, mask_f16, rp + rr, key));
                scores[(int64_t) (rp + rr)*n_kv + key] = I;
            }
        }
    }
}

// q8_0 keys: thread (key, head), MIX_KW / H keys per CTA. The CTA stages its keys' records with 16-B loads into padded
// shared memory (odd word stride: the keys of a warp hit distinct banks, the H lanes of a key broadcast) and the query
// rows with a padded head stride (conflict-free float4 reads).
static __host__ __device__ constexpr int mix_q_ld(const int D) {
    return D + 4;
}

template <int D, int H>
static __global__ void __launch_bounds__(MIX_KW) k_mallard_ix_score_q8_0(
        const char * __restrict__ k, const int64_t k_nb2, const int n_kv,
        const char * __restrict__ q, const int64_t q_nb1, const int64_t q_nb2, const int n_rows,
        const char * __restrict__ mask, const int64_t m_nb1, const int mask_f16,
        float * __restrict__ scores, unsigned * __restrict__ ws_zero, const int ws_n) {
    constexpr int RB  = D/32*34;      // record bytes
    constexpr int RW  = RB/4;         // record words
    constexpr int SW  = RW | 1;       // padded smem stride
    constexpr int KPC = MIX_KW/H;     // keys per CTA
    constexpr int NV  = (KPC*RW/4 + MIX_KW - 1)/MIX_KW; // 16-B vectors per thread when staging
    constexpr int QLD = mix_q_ld(D);

    extern __shared__ uint32_t mix_smem[];
    uint32_t * s_rec = mix_smem;
    float    * s_q   = reinterpret_cast<float *>(mix_smem + KPC*SW);

    const int tid = threadIdx.x;
    const int hk  = tid % H, kl = tid / H;
    const int s0  = blockIdx.x*KPC;
    mix_zero_ws(ws_zero, ws_n);
    const int nk  = min(KPC, n_kv - s0);

    // ---- stage the records of keys [s0, s0 + nk): all loads in flight before the stores
    const char * src = k + s0*k_nb2;
    if (k_nb2 == RB && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const int nw = nk*RW;
        const int nv = nw/4;
        uint4 buf[NV];
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int v = tid + i*MIX_KW;
            if (v < nv) {
                buf[i] = __ldg(reinterpret_cast<const uint4 *>(src) + v);
            }
        }
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int v = tid + i*MIX_KW;
            if (v < nv) {
                const uint32_t ww[4] = { buf[i].x, buf[i].y, buf[i].z, buf[i].w };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int wi  = 4*v + c;
                    const int key = wi / RW;
                    s_rec[key*SW + (wi - key*RW)] = ww[c];
                }
            }
        }
        for (int wi = 4*nv + tid; wi < nw; wi += MIX_KW) {
            const int key = wi / RW;
            s_rec[key*SW + (wi - key*RW)] = __ldg(reinterpret_cast<const uint32_t *>(src) + wi);
        }
    } else {
        for (int wi = tid; wi < nk*RW; wi += MIX_KW) {
            const int key = wi / RW;
            const int c   = wi - key*RW;
            s_rec[key*SW + c] = __ldg(reinterpret_cast<const uint32_t *>(src + key*k_nb2) + c);
        }
    }

    const int  key   = s0 + kl;
    const bool valid = kl < nk;
    const uint32_t * w = s_rec + (valid ? kl : 0)*SW;
    for (int rp = 0; rp < n_rows; rp += MIX_ROWS) {
        const int nr = min(MIX_ROWS, n_rows - rp);
        __syncthreads(); // staging done / the previous pass's q reads done
        for (int e = tid; e < nr*H*D; e += MIX_KW) {
            const int rh = e / D, i = e - rh*D; // rh = rr*H + h
            const int rr = rh / H, h = rh - rr*H;
            s_q[rh*QLD + i] = reinterpret_cast<const float *>(q + (rp + rr)*q_nb2 + h*q_nb1)[i];
        }
        __syncthreads();
        const float * s_qh = s_q + hk*QLD;
        switch (nr) {
            case 1: { float acc[1] = {}; mix_dot1_q8_0<D, 1>(w, s_qh, H*QLD, acc); mix_store1<H, 1>(acc, nr, hk, valid, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
            case 2: { float acc[2] = {}; mix_dot1_q8_0<D, 2>(w, s_qh, H*QLD, acc); mix_store1<H, 2>(acc, nr, hk, valid, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
            case 3: { float acc[3] = {}; mix_dot1_q8_0<D, 3>(w, s_qh, H*QLD, acc); mix_store1<H, 3>(acc, nr, hk, valid, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
            default:{ float acc[4] = {}; mix_dot1_q8_0<D, 4>(w, s_qh, H*QLD, acc); mix_store1<H, 4>(acc, nr, hk, valid, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
        }
    }
}

// f32 / f16 key caches (the exact and fp8emu parity modes): one thread per key, its row read from global memory
template <int H, typename T>
static __global__ void __launch_bounds__(MIX_KW) k_mallard_ix_score_gen(
        const char * __restrict__ k, const int64_t k_nb2, const int n_kv, const int D,
        const char * __restrict__ q, const int64_t q_nb1, const int64_t q_nb2, const int n_rows,
        const char * __restrict__ mask, const int64_t m_nb1, const int mask_f16,
        float * __restrict__ scores, unsigned * __restrict__ ws_zero, const int ws_n) {
    extern __shared__ uint32_t mix_smem[];
    float * s_q = reinterpret_cast<float *>(mix_smem);
    mix_zero_ws(ws_zero, ws_n);

    const int  key   = blockIdx.x*MIX_KW + threadIdx.x;
    const bool valid = key < n_kv;
    const T  * row   = reinterpret_cast<const T *>(k + (valid ? key : 0)*k_nb2);

    for (int rp = 0; rp < n_rows; rp += MIX_ROWS) {
        const int nr = min(MIX_ROWS, n_rows - rp);
        __syncthreads();
        mix_stage_q<H>(s_q, q, q_nb1, q_nb2, D, rp, nr);
        __syncthreads();
        if (!valid) {
            continue;
        }
        float acc[MIX_ROWS][H] = {};
        for (int i = 0; i < D; ++i) {
            const float kf = ggml_cuda_cast<float>(row[i]);
#pragma unroll
            for (int rr = 0; rr < MIX_ROWS; ++rr) {
                if (rr < nr) {
#pragma unroll
                    for (int h = 0; h < H; ++h) {
                        acc[rr][h] = __fmaf_rn(s_q[(rr*H + h)*D + i], kf, acc[rr][h]);
                    }
                }
            }
        }
        for (int rr = 0; rr < nr; ++rr) {
            float I = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                I = __fadd_rn(I, acc[rr][h] > 0.0f ? acc[rr][h] : 0.0f);
            }
            I = __fadd_rn(I, mix_mask(mask, m_nb1, mask_f16, rp + rr, key));
            scores[(int64_t) (rp + rr)*n_kv + key] = I;
        }
    }
}

// ================================================================================================ top-k select

static constexpr int MTK_THREADS = 512;
static constexpr int MTK_WARPS   = MTK_THREADS / 32;
static constexpr int MTK_ITEMS   = 4;                       // emit: consecutive elements per thread
static constexpr int MTK_TILE    = MTK_THREADS * MTK_ITEMS;
static constexpr int MTK_CPR_MAX = 256;
static constexpr int MTK_MIN_PER_CTA = 2048;                // auto split: elements per CTA at least this
static constexpr int MTK_CPR_AUTO    = 64;                  // auto split: at most this many CTAs per row
static constexpr int MTK_CACHE   = 5632;                    // a chunk up to this many keys is read from global once
static constexpr int MTK_CAND    = 64;                      // pass-3 shortcut: <= this many keys share v_k's 21-bit prefix
// per-row workspace (u32), zero at launch: [0] barrier, [1] unused, [2] select flag, [3] candidate count,
// [4 + 3 p ..] select result of phase p, h1 [2048], h2 [2048], h3 [1024], gt [CPR_MAX], eq [CPR_MAX], cand [CAND]
static constexpr int MTK_WS_BAR = 0, MTK_WS_FLAG = 2, MTK_WS_CANDN = 3, MTK_WS_RES = 4, MTK_WS_H1 = 32,
                     MTK_WS_H2 = MTK_WS_H1 + 2048, MTK_WS_H3 = MTK_WS_H2 + 2048, MTK_WS_GT = MTK_WS_H3 + 1024,
                     MTK_WS_EQ = MTK_WS_GT + MTK_CPR_MAX, MTK_WS_CAND = MTK_WS_EQ + MTK_CPR_MAX,
                     MTK_WS_ROW = MTK_WS_CAND + MTK_CAND;
static constexpr unsigned MTK_FULL = 0xffffffffu;

// order-preserving u32 of an fp32 score, -0.0 canonicalised to +0.0 first
static __device__ __forceinline__ unsigned mtk_order_key(const float x) {
    const unsigned b = x == 0.0f ? 0u : __float_as_uint(x);
    return (b >> 31) ? ~b : (b | 0x80000000u);
}

// barrier of the cpr CTAs of one row; `target` = phase * cpr (a monotone counter)
static __device__ __forceinline__ void mtk_row_barrier(unsigned * bar, const unsigned target) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(bar) : "memory");
        unsigned v;
        while (true) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
            if (v >= target) {
                break;
            }
        }
    }
    __syncthreads();
}

// warp-aggregated smem histogram add; every lane of the warp calls it (valid = it has an element)
static __device__ __forceinline__ void mtk_hist_add(unsigned * sh, const unsigned bin, const bool valid) {
    const unsigned key   = valid ? bin : 0xffffffffu;
    const unsigned peers = __match_any_sync(MTK_FULL, key);
    const int leader = __ffs(peers) - 1;
    if (valid && (int) (threadIdx.x & 31) == leader) {
        atomicAdd(&sh[bin], (unsigned) __popc(peers));
    }
}

// block-wide exclusive scan of one u32 per thread; returns the exclusive prefix, *total = the sum
static __device__ __forceinline__ unsigned mtk_block_excl_scan(const unsigned v, unsigned * s_warp, unsigned * total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned y = __shfl_up_sync(MTK_FULL, x, off);
        if (lane >= off) {
            x += y;
        }
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        unsigned w = lane < MTK_WARPS ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned y = __shfl_up_sync(MTK_FULL, w, off);
            if (lane >= off) {
                w += y;
            }
        }
        if (lane < MTK_WARPS) {
            s_warp[lane] = w;
        }
    }
    __syncthreads();
    const unsigned before = warp > 0 ? s_warp[warp - 1] : 0u;
    *total = s_warp[MTK_WARPS - 1];
    __syncthreads();
    return before + x - v;
}

// scan a global histogram of nb bins from the top: the bin holding the kk-th largest key, and the keys above it
static __device__ __forceinline__ void mtk_hist_select(const unsigned * gh, const int nb, const unsigned kk, unsigned * s_warp,
                                                       int * s_bin, unsigned * s_above) {
    const int per = nb / MTK_THREADS; // 4 or 2
    const int top = nb - 1 - (int) threadIdx.x*per;
    unsigned loc[4];
    unsigned sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        loc[j] = j < per ? __ldcg(gh + top - j) : 0u;
        sum += loc[j];
    }
    unsigned tot;
    unsigned ex = mtk_block_excl_scan(sum, s_warp, &tot);
    if (ex < kk && ex + sum >= kk) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < per) {
                if (ex + loc[j] >= kk) {
                    *s_bin   = top - j;
                    *s_above = ex;
                    break;
                }
                ex += loc[j];
            }
        }
    }
    __syncthreads();
}

// barrier of the row's CTAs fused with the histogram select: the LAST CTA to arrive scans the histogram, publishes
// (bin, above, bin count) and releases the flag; the others wait on the flag. Then every CTA zeroes its share of it.
static __device__ __forceinline__ void mtk_barrier_select(unsigned * ws, unsigned * gh, const int nb, const unsigned phase_bar,
                                                          const unsigned phase_sel, const unsigned kk, unsigned * s_warp,
                                                          int * s_bin, unsigned * s_above, unsigned * s_cnt, const int c,
                                                          const int cpr) {
    __syncthreads();
    __shared__ unsigned s_last;
    if (threadIdx.x == 0) {
        unsigned old;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(ws + MTK_WS_BAR) : "memory");
        s_last = old + 1 == phase_bar ? 1u : 0u;
    }
    __syncthreads();
    unsigned * res = ws + MTK_WS_RES + 3*(phase_sel - 1);
    if (s_last) {
        mtk_hist_select(gh, nb, kk, s_warp, s_bin, s_above);
        if (threadIdx.x == 0) {
            const unsigned cnt = __ldcg(gh + *s_bin);
            *s_cnt = cnt;
            res[0] = (unsigned) *s_bin;
            res[1] = *s_above;
            res[2] = cnt;
            asm volatile("st.release.gpu.u32 [%0], %1;" ::"l"(ws + MTK_WS_FLAG), "r"(phase_sel) : "memory");
        }
    } else if (threadIdx.x == 0) {
        unsigned v;
        while (true) {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(ws + MTK_WS_FLAG) : "memory");
            if (v >= phase_sel) {
                break;
            }
        }
        *s_bin   = (int) __ldcg(res);
        *s_above = __ldcg(res + 1);
        *s_cnt   = __ldcg(res + 2);
    }
    __syncthreads();
    const int per = (nb + cpr - 1) / cpr;
    for (int b = c*per + (int) threadIdx.x; b < min(nb, (c + 1)*per); b += MTK_THREADS) {
        gh[b] = 0u;
    }
}

// grid (cpr, rows of this launch); row r = row0 + blockIdx.y has n scores at scores + r*ld, its k cells go to out + r*out_ld
static __global__ void __launch_bounds__(MTK_THREADS) k_mallard_topk(const float * __restrict__ scores, const int64_t ld,
                                                                    const int n, const int kk_, int * __restrict__ out_all,
                                                                    const int64_t out_ld, unsigned * __restrict__ workspace,
                                                                    const int row0, const int cpr) {
    __shared__ unsigned sh[2048];
    __shared__ unsigned s_keys[MTK_CACHE];
    __shared__ unsigned s_warp[MTK_WARPS];
    __shared__ int      s_bin;
    __shared__ unsigned s_above;
    __shared__ unsigned s_cnt;

    const int r   = row0 + blockIdx.y;
    const int c   = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned k = (unsigned) kk_;
    int * out = out_all + r*out_ld;
    const int chunk = (n + cpr - 1) / cpr;
    const int lo = min(n, c*chunk), hi = min(n, lo + chunk);

    if (n <= (int) k) { // every cell
        for (int i = lo + tid; i < hi; i += MTK_THREADS) {
            out[i] = i;
        }
        return;
    }

    unsigned * ws = workspace + (int64_t) blockIdx.y*MTK_WS_ROW;
    const float * sr = scores + r*ld;
    const unsigned ucpr = (unsigned) cpr;
    const bool cached = hi - lo <= MTK_CACHE;
    auto tile_keys = [&](int base, unsigned (&key)[MTK_ITEMS], bool (&v)[MTK_ITEMS]) {
#pragma unroll
        for (int j = 0; j < MTK_ITEMS; ++j) {
            const int i = base + j*MTK_THREADS + tid;
            v[j]   = i < hi;
            key[j] = v[j] ? (cached ? s_keys[i - lo] : mtk_order_key(sr[i])) : 0u;
        }
    };

    // ---- pass 1: bits [31:21]
    unsigned ph = 0;
    for (int b = tid; b < 2048; b += MTK_THREADS) {
        sh[b] = 0;
    }
    __syncthreads();
    for (int base = lo; base < hi; base += MTK_TILE) {
        unsigned key[MTK_ITEMS];
        bool v[MTK_ITEMS];
#pragma unroll
        for (int j = 0; j < MTK_ITEMS; ++j) {
            const int i = base + j*MTK_THREADS + tid;
            v[j]   = i < hi;
            key[j] = v[j] ? mtk_order_key(sr[i]) : 0u;
        }
#pragma unroll
        for (int j = 0; j < MTK_ITEMS; ++j) {
            if (cached && v[j]) {
                s_keys[base + j*MTK_THREADS + tid - lo] = key[j];
            }
            mtk_hist_add(sh, key[j] >> 21, v[j]);
        }
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += MTK_THREADS) {
        if (sh[b] != 0) {
            atomicAdd(ws + MTK_WS_H1 + b, sh[b]);
        }
    }
    mtk_barrier_select(ws, ws + MTK_WS_H1, 2048, (++ph)*ucpr, 1u, k, s_warp, &s_bin, &s_above, &s_cnt, c, cpr);
    const unsigned b1 = (unsigned) s_bin;
    const unsigned k2 = k - s_above;

    // ---- pass 2: bits [20:10] of the keys in b1; count the keys above b1
    for (int b = tid; b < 2048; b += MTK_THREADS) {
        sh[b] = 0;
    }
    __syncthreads();
    unsigned gt = 0;
    for (int base = lo; base < hi; base += MTK_TILE) {
        unsigned key[MTK_ITEMS];
        bool v[MTK_ITEMS];
        tile_keys(base, key, v);
#pragma unroll
        for (int j = 0; j < MTK_ITEMS; ++j) {
            const unsigned d1 = key[j] >> 21;
            gt += (v[j] && d1 > b1) ? 1u : 0u;
            mtk_hist_add(sh, (key[j] >> 10) & 0x7ffu, v[j] && d1 == b1);
        }
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += MTK_THREADS) {
        if (sh[b] != 0) {
            atomicAdd(ws + MTK_WS_H2 + b, sh[b]);
        }
    }
    mtk_barrier_select(ws, ws + MTK_WS_H2, 2048, (++ph)*ucpr, 2u, k2, s_warp, &s_bin, &s_above, &s_cnt, c, cpr);
    const unsigned p21 = (b1 << 11) | (unsigned) s_bin;
    const unsigned k3  = k2 - s_above;
    const unsigned n21 = s_cnt; // keys (row-wide) with the 21-bit prefix p21; k3 <= n21

    unsigned vk, need, run_eq, run_sel;
    if (n21 <= (unsigned) MTK_CAND) {
        // ---- pass 3 shortcut: the <= 64 keys with prefix p21 go to a row-wide list (owner CTA, low 10 bits); one
        // barrier, then every CTA finds v_k among them and its own prefix counts locally
        for (int base = lo; base < hi; base += MTK_TILE) {
            unsigned key[MTK_ITEMS];
            bool v[MTK_ITEMS];
            tile_keys(base, key, v);
#pragma unroll
            for (int j = 0; j < MTK_ITEMS; ++j) {
                const unsigned p = key[j] >> 10;
                gt += (v[j] && (key[j] >> 21) == b1 && p > p21) ? 1u : 0u;
                if (v[j] && p == p21) {
                    const unsigned slot = atomicAdd(ws + MTK_WS_CANDN, 1u);
                    ws[MTK_WS_CAND + slot] = ((unsigned) c << 10) | (key[j] & 0x3ffu);
                }
            }
        }
        unsigned tot_gt;
        (void) mtk_block_excl_scan(gt, s_warp, &tot_gt);
        if (tid == 0) {
            ws[MTK_WS_GT + c] = tot_gt;
        }
        mtk_row_barrier(ws + MTK_WS_BAR, (++ph)*ucpr);
        __shared__ unsigned s_cand[MTK_CAND];
        unsigned mine = 0xffffffffu;
        if (tid < (int) n21) {
            mine = __ldcg(ws + MTK_WS_CAND + tid);
            s_cand[tid] = mine;
        }
        __syncthreads();
        if (tid < (int) n21) {
            const unsigned lv = mine & 0x3ffu;
            unsigned above = 0, atleast = 0;
            for (int e = 0; e < (int) n21; ++e) {
                const unsigned ov = s_cand[e] & 0x3ffu;
                above   += ov >  lv ? 1u : 0u;
                atleast += ov >= lv ? 1u : 0u;
            }
            if (above < k3 && atleast >= k3) { // lv is the k3-th largest (every holder agrees)
                s_bin   = (int) lv;
                s_above = above;
            }
        }
        __syncthreads();
        const unsigned b3 = (unsigned) s_bin;
        vk   = (p21 << 10) | b3;
        need = k3 - s_above;
        // prefix over the preceding CTAs: their #(> v_k) and #(== v_k)
        unsigned gt_b = tid < c ? __ldcg(ws + MTK_WS_GT + tid) : 0u;
        unsigned eq_b = 0;
        if (tid < (int) n21) {
            const unsigned owner = mine >> 10, lv = mine & 0x3ffu;
            if ((int) owner < c) {
                gt_b += lv >  b3 ? 1u : 0u;
                eq_b += lv == b3 ? 1u : 0u;
            }
        }
        unsigned gt_all, eq_all;
        (void) mtk_block_excl_scan(gt_b, s_warp, &gt_all);
        (void) mtk_block_excl_scan(eq_b, s_warp, &eq_all);
        run_eq  = eq_all;
        run_sel = gt_all + min(eq_all, need);
    } else {
        // ---- pass 3: bits [9:0] of the keys with prefix p21; count the keys in b1 above p21
        for (int b = tid; b < 1024; b += MTK_THREADS) {
            sh[b] = 0;
        }
        __syncthreads();
        for (int base = lo; base < hi; base += MTK_TILE) {
            unsigned key[MTK_ITEMS];
            bool v[MTK_ITEMS];
            tile_keys(base, key, v);
#pragma unroll
            for (int j = 0; j < MTK_ITEMS; ++j) {
                const unsigned p = key[j] >> 10;
                gt += (v[j] && (key[j] >> 21) == b1 && p > p21) ? 1u : 0u;
                mtk_hist_add(sh, key[j] & 0x3ffu, v[j] && p == p21);
            }
        }
        __syncthreads();
        for (int b = tid; b < 1024; b += MTK_THREADS) {
            if (sh[b] != 0) {
                atomicAdd(ws + MTK_WS_H3 + b, sh[b]);
            }
        }
        mtk_barrier_select(ws, ws + MTK_WS_H3, 1024, (++ph)*ucpr, 3u, k3, s_warp, &s_bin, &s_above, &s_cnt, c, cpr);
        const unsigned b3 = (unsigned) s_bin;
        vk   = (p21 << 10) | b3;
        need = k3 - s_above; // >= 1 equal keys to take, row-wide

        // ---- counts: this CTA's #(> v_k) and #(== v_k) (the pass-3 histogram is still in smem)
        for (int b = tid; b < 1024; b += MTK_THREADS) {
            if ((unsigned) b > b3) {
                gt += sh[b];
            }
        }
        unsigned tot_gt;
        (void) mtk_block_excl_scan(gt, s_warp, &tot_gt);
        const unsigned my_eq = sh[b3];
        if (tid == 0) {
            ws[MTK_WS_GT + c] = tot_gt;
            ws[MTK_WS_EQ + c] = my_eq;
        }
        mtk_row_barrier(ws + MTK_WS_BAR, (++ph)*ucpr);

        // exclusive prefix over the preceding CTAs: equal keys before, and selected keys before
        const unsigned eqc = tid < c ? __ldcg(ws + MTK_WS_EQ + tid) : 0u;
        const unsigned gtc = tid < c ? __ldcg(ws + MTK_WS_GT + tid) : 0u;
        unsigned eq_all;
        const unsigned eqb  = mtk_block_excl_scan(eqc, s_warp, &eq_all);
        const unsigned take = eqb >= need ? 0u : min(eqc, need - eqb);
        unsigned sel_all;
        (void) mtk_block_excl_scan(gtc + take, s_warp, &sel_all);
        run_eq  = eq_all;
        run_sel = sel_all;
    }

    // ---- emit, in cell order
    for (int base = lo; base < hi; base += MTK_TILE) {
        const int i0 = base + tid*MTK_ITEMS;
        unsigned flags = 0, ngt = 0, neq = 0; // bit 2j: gt, bit 2j+1: eq
#pragma unroll
        for (int j = 0; j < MTK_ITEMS; ++j) {
            const int i = i0 + j;
            if (i < hi) {
                const unsigned key = cached ? s_keys[i - lo] : mtk_order_key(sr[i]);
                if (key > vk) {
                    flags |= 1u << (2*j);
                    ++ngt;
                } else if (key == vk) {
                    flags |= 2u << (2*j);
                    ++neq;
                }
            }
        }
        unsigned tot;
        const unsigned ex = mtk_block_excl_scan(ngt | (neq << 16), s_warp, &tot);
        unsigned g_ex = ex & 0xffffu, e_ex = ex >> 16;
        const unsigned base_take = min(run_eq, need);
#pragma unroll
        for (int j = 0; j < MTK_ITEMS; ++j) {
            const unsigned f = (flags >> (2*j)) & 3u;
            if (f == 0) {
                continue;
            }
            const unsigned E   = run_eq + e_ex;
            const unsigned pos = run_sel + g_ex + (min(E, need) - base_take);
            if (f == 1u) {
                out[pos] = i0 + j;
                ++g_ex;
            } else {
                if (E < need) {
                    out[pos] = i0 + j;
                }
                ++e_ex;
            }
        }
        const unsigned t_gt = tot & 0xffffu, t_eq = tot >> 16;
        run_sel += t_gt + (min(run_eq + t_eq, need) - base_take);
        run_eq  += t_eq;
    }
}

struct mallard_topk_dev_info {
    int cap  = -1; // co-resident top-k CTAs on the device (blocks/SM x SMs), 0 = no cooperative launch
};
static mallard_topk_dev_info g_mtk_info[GGML_CUDA_MAX_DEVICES];

static int mallard_topk_capacity(const int device) {
    mallard_topk_dev_info & di = g_mtk_info[device];
    if (di.cap < 0) {
        ggml_cuda_set_device(device);
        int sms = 0, per = 0, coop = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms,  cudaDevAttrMultiProcessorCount, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch,   device));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_mallard_topk, MTK_THREADS, 0));
        di.cap = coop ? per*sms : 0;
    }
    return di.cap;
}

static int mallard_topk_cpr(const int rows, const int n, const int cap) {
    int want = (n + MTK_MIN_PER_CTA - 1) / MTK_MIN_PER_CTA;
    want = std::max(1, std::min(want, MTK_CPR_AUTO));
    const int fit = std::max(1, rows > 0 ? cap / rows : cap);
    return std::min(want, fit);
}

// ------------------------------------------------------------------------------------------------ op

bool ggml_cuda_mallard_indexer_topk_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * mask = dst->src[2];
    if (mallard_topk_capacity(device) <= 0) {
        return false;
    }
    if (q->ne[3] != 1 || dst->ne[0] > INT_MAX/2 || k->ne[2] > INT_MAX/2) {
        return false;
    }
    const int64_t D = q->ne[0];
    const int64_t H = q->ne[1];
    if (H != 1 && H != 2 && H != 4 && H != 8) {
        return false;
    }
    if (q->nb[1] % sizeof(float) != 0 || q->nb[2] % sizeof(float) != 0 || mask->nb[1] % ggml_type_size(mask->type) != 0) {
        return false;
    }
    if ((size_t) MIX_ROWS*H*mix_q_ld((int) D)*sizeof(float) > 48*1024) {
        return false;
    }
    switch (k->type) {
        case GGML_TYPE_Q8_0:
            return (D == 64 || D == 128 || D == 256) && k->nb[2] % 4 == 0;
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
            return true;
        default:
            return false;
    }
}

template <int D, int H>
static void mallard_ix_score_q8_0_launch(const dim3 grid, const size_t smem, cudaStream_t stream,
        const char * kd, const int64_t k_nb2, const int n_kv, const char * qd, const int64_t q_nb1, const int64_t q_nb2,
        const int n_rows, const char * md, const int64_t m_nb1, const int m_f16, float * scores, unsigned * ws, const int ws_n) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    if (!attr_set[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_mallard_ix_score_q8_0<D, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96*1024));
        attr_set[dev] = true;
    }
    k_mallard_ix_score_q8_0<D, H><<<grid, MIX_KW, smem, stream>>>(kd, k_nb2, n_kv, qd, q_nb1, q_nb2, n_rows, md, m_nb1, m_f16, scores, ws, ws_n);
}

template <int H>
static void mallard_ix_score_launch(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * mask, float * scores,
                                    unsigned * ws, const int ws_n, cudaStream_t stream) {
    const int     D      = q->ne[0];
    const int     n_rows = q->ne[2];
    const int     n_kv   = k->ne[2];
    const int     m_f16  = mask->type == GGML_TYPE_F16;
    const dim3    grid((n_kv + MIX_KW - 1) / MIX_KW);
    const size_t  smem_q = (size_t) MIX_ROWS*H*D*sizeof(float);
    const dim3    grid_q8((n_kv + MIX_KW/H - 1) / (MIX_KW/H));

    const char * kd = (const char *) k->data;
    const char * qd = (const char *) q->data;
    const char * md = (const char *) mask->data;

    if (k->type == GGML_TYPE_Q8_0) {
        const size_t smem = (size_t) (MIX_KW/H)*((D/32*34/4) | 1)*sizeof(uint32_t) + (size_t) MIX_ROWS*H*mix_q_ld(D)*sizeof(float);
        switch (D) {
            case  64: mallard_ix_score_q8_0_launch< 64, H>(grid_q8, smem, stream, kd, k->nb[2], n_kv, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores, ws, ws_n); break;
            case 128: mallard_ix_score_q8_0_launch<128, H>(grid_q8, smem, stream, kd, k->nb[2], n_kv, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores, ws, ws_n); break;
            case 256: mallard_ix_score_q8_0_launch<256, H>(grid_q8, smem, stream, kd, k->nb[2], n_kv, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores, ws, ws_n); break;
            default: GGML_ABORT("mallard_indexer_topk: unsupported head size %d", D);
        }
    } else if (k->type == GGML_TYPE_F32) {
        k_mallard_ix_score_gen<H, float><<<grid, MIX_KW, smem_q, stream>>>(kd, k->nb[2], n_kv, D, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores, ws, ws_n);
    } else {
        k_mallard_ix_score_gen<H, half><<<grid, MIX_KW, smem_q, stream>>>(kd, k->nb[2], n_kv, D, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores, ws, ws_n);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool mallard_topk_coop() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_TOPK_COOP");
        return !(v && *v && atoi(v) == 0);
    }();
    return on;
}

void ggml_cuda_mallard_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * mask = dst->src[2];

    GGML_ASSERT(q->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int n_rows = q->ne[2];
    const int n_kv   = k->ne[2];
    const int top_k  = dst->ne[0];
    const int H      = q->ne[1];

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    int * out = (int *) dst->data;
    const int64_t out_ld = dst->nb[1] / sizeof(int32_t);

    static const int cpr_env = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_TOPK_CPR"); // tuning: CTAs per row (default: auto)
        return v && *v ? atoi(v) : 0;
    }();
    const int cap = mallard_topk_capacity(ctx.device);
    GGML_ASSERT(cap > 0);
    int cpr = mallard_topk_cpr(n_rows, n_kv, cap);
    if (cpr_env > 0) {
        cpr = std::min(cpr_env, std::max(1, cap / std::max(1, n_rows)));
    }
    cpr = std::min(cpr, MTK_CPR_MAX);
    const int rows_per_launch = std::min(n_rows, std::max(1, cap / cpr));

    ggml_cuda_pool_alloc<float>    scores(pool, (size_t) n_rows*n_kv);
    ggml_cuda_pool_alloc<unsigned> ws(pool, (size_t) rows_per_launch*MTK_WS_ROW);
    unsigned * wsp = ws.get();

    // the score kernel zeroes the first top-k launch's workspace
    const int ws_n = rows_per_launch*MTK_WS_ROW;
    switch (H) {
        case 1: mallard_ix_score_launch<1>(q, k, mask, scores.get(), wsp, ws_n, stream); break;
        case 2: mallard_ix_score_launch<2>(q, k, mask, scores.get(), wsp, ws_n, stream); break;
        case 4: mallard_ix_score_launch<4>(q, k, mask, scores.get(), wsp, ws_n, stream); break;
        case 8: mallard_ix_score_launch<8>(q, k, mask, scores.get(), wsp, ws_n, stream); break;
        default: GGML_ABORT("mallard_indexer_topk: unsupported head count %d", H);
    }

    const float * sp = scores.get();
    int64_t ld = n_kv;
    int kk = top_k;
    int n = n_kv;
    for (int row0 = 0; row0 < n_rows; row0 += rows_per_launch) {
        const int nr = std::min(n_rows - row0, rows_per_launch);
        if (row0 > 0) {
            CUDA_CHECK(cudaMemsetAsync(wsp, 0, (size_t) nr*MTK_WS_ROW*sizeof(unsigned), stream));
        }
        int r0 = row0;
        if (mallard_topk_coop()) {
            void * params[] = { (void *) &sp, (void *) &ld, (void *) &n, (void *) &kk, (void *) &out, (void *) &out_ld,
                                (void *) &wsp, (void *) &r0, (void *) &cpr };
            CUDA_CHECK(cudaLaunchCooperativeKernel((const void *) k_mallard_topk, dim3(cpr, nr), dim3(MTK_THREADS), params, 0, stream));
        } else {
            k_mallard_topk<<<dim3(cpr, nr), MTK_THREADS, 0, stream>>>(sp, ld, n, kk, out, out_ld, wsp, r0, cpr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// ================================================================================================ sparse MLA read

static constexpr int MSA_WARPS    = 8;
static constexpr int MSA_THREADS  = MSA_WARPS*32;
static constexpr int MSA_KT       = 32;   // keys per tile
static constexpr int MSA_Q4       = 20;   // bytes per q4_1 block
static constexpr int MSA_MIN_KEYS = 64;   // keys per split at least
static constexpr int MSA_MAX_SPLITS = 256;
static constexpr int MSA_MAX_G    = 8;

struct mallard_attn_args {
    int     n_rows, H, G, rot, r, n_keys, n_splits, keys_per_split;
    float   scale;
    const char    * q_lat;  int64_t ql_nb1, ql_nb2;  // f32 [r,   n_rows, H]
    const char    * q_rope; int64_t qr_nb1, qr_nb2;  // f32 [rot, n_rows, H]
    const int32_t * idx;    int64_t idx_ld;          // [n_keys, n_rows] (elements)
    const char    * kv;     int64_t kv_nb1;          // q4_1 rows
    const char    * s;      int64_t s_nb1;           // f32 [G, n_kv]
    const char    * mask;   int64_t m_nb1; int mask_f16;
    float * part_o;   // [n_rows][n_splits][H][r]
    float * part_ml;  // [n_rows][n_splits][H][2]
    float * out;      // [H][n_rows][r]
};

static __device__ __forceinline__ uint32_t msa_pack_h2(const float lo, const float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ float msa_half_bits(const uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xffffu)));
}

// x = q * d + m, two fp32 roundings
static __device__ __forceinline__ float msa_q4_val(const uint32_t nib, const float d, const float m) {
    return __fadd_rn(__fmul_rn(static_cast<float>(nib), d), m);
}

static __device__ __forceinline__ void msa_mma16816(float c[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// two consecutive latent elements (kp, kp + 1 of half block hi of block b) of one key as an f16 pair
static __device__ __forceinline__ uint32_t msa_score_pair(const uint8_t * rec, const int b, const int hi, const int kp) {
    const uint8_t * blk = rec + b*MSA_Q4;
    const uint32_t dm = *reinterpret_cast<const uint32_t *>(blk);
    const float d = msa_half_bits(dm), m = msa_half_bits(dm >> 16);
    const uint32_t two = *reinterpret_cast<const uint16_t *>(blk + 4 + kp);
    const uint32_t n0 = hi ? ((two >> 4) & 0xfu)  : (two & 0xfu);
    const uint32_t n1 = hi ? ((two >> 12) & 0xfu) : ((two >> 8) & 0xfu);
    return msa_pack_h2(msa_q4_val(n0, d, m), msa_q4_val(n1, d, m));
}

// the same pair as fp32 values (exact dequant: two fp32 roundings)
static __device__ __forceinline__ float2 msa_score_vals(const uint8_t * rec, const int b, const int hi, const int kp) {
    const uint8_t * blk = rec + b*MSA_Q4;
    const uint32_t dm = *reinterpret_cast<const uint32_t *>(blk);
    const float d = msa_half_bits(dm), m = msa_half_bits(dm >> 16);
    const uint32_t two = *reinterpret_cast<const uint16_t *>(blk + 4 + kp);
    const uint32_t n0 = hi ? ((two >> 4) & 0xfu)  : (two & 0xfu);
    const uint32_t n1 = hi ? ((two >> 12) & 0xfu) : ((two >> 8) & 0xfu);
    return make_float2(msa_q4_val(n0, d, m), msa_q4_val(n1, d, m));
}

// x = hi + lo with hi, lo f16: the pair (x0, x1) as packed hi and lo halves (lo carries the next 11 bits)
static __device__ __forceinline__ void msa_split_h2(const float x0, const float x1, uint32_t & hi, uint32_t & lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(__fsub_rn(x0, hf.x), __fsub_rn(x1, hf.y));
    hi = *reinterpret_cast<const uint32_t *>(&h);
    lo = *reinterpret_cast<const uint32_t *>(&l);
}

// latent elements gid and gid + 8 of half block (b, hi) of one key
static __device__ __forceinline__ void msa_pv_vals(const uint8_t * rec, const int b, const int hi, const int gid, float & v0, float & v8) {
    const uint8_t * blk = rec + b*MSA_Q4;
    const uint32_t dm = *reinterpret_cast<const uint32_t *>(blk);
    const float d = msa_half_bits(dm), m = msa_half_bits(dm >> 16);
    const uint32_t q0 = blk[4 + gid], q8 = blk[4 + gid + 8];
    v0 = msa_q4_val(hi ? (q0 >> 4) : (q0 & 0xfu), d, m);
    v8 = msa_q4_val(hi ? (q8 >> 4) : (q8 & 0xfu), d, m);
}

static __device__ __forceinline__ float msa_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float msa_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static constexpr int MSA_STAGES   = 2;           // record tiles in flight (cp.async double buffer)
static constexpr int MSA_PT_LD    = MSA_KT + 8;  // P row stride (elements): conflict-free B-fragment reads
static constexpr int MSA_HPER_MAX = 8;           // heads per rope work item

static __device__ __forceinline__ void msa_cp_async16(void * dst, const void * src, const bool valid) {
    const unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    const int n = valid ? 16 : 0; // 0: zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(src), "r"(n));
}

static __device__ __forceinline__ void msa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void msa_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

struct msa_smem {
    int    rec_bytes, rec_ld, npad, pld;
    size_t off_rec, off_part, off_pt, off_qr, off_m, off_l, off_alpha, off_slot, off_sg, off_mv, total;
};

static __host__ __device__ inline size_t msa_align16(const size_t v) {
    return (v + 15) & ~static_cast<size_t>(15);
}

// records at an odd multiple of 16 bytes (the 8 keys of an A fragment hit distinct banks), score slices at npad + 2
static __host__ __device__ inline msa_smem msa_layout(const int rec_bytes, const int H, const int G, const int rot, const int nt) {
    msa_smem s;
    s.rec_bytes = rec_bytes;
    s.rec_ld    = (rec_bytes/16) % 2 == 0 ? rec_bytes + 16 : rec_bytes;
    s.npad      = nt*8;
    s.pld       = s.npad + 2;
    size_t o = 0;
    s.off_rec   = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*s.rec_ld);
    s.off_part  = o; o = msa_align16(o + (size_t) MSA_WARPS*MSA_KT*s.pld*4);
    s.off_pt    = o; o = msa_align16(o + (size_t) s.npad*MSA_PT_LD*4);  // f16 P, or fp32 P (EX)
    s.off_qr    = o; o = msa_align16(o + (size_t) H*rot*4);
    s.off_m     = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_l     = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_alpha = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_slot  = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*4);
    s.off_sg    = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*G*4);
    s.off_mv    = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*4);
    s.total = o;
    return s;
}

// grid (n_splits, n_rows). Warp w owns the latent slice [w r / 8, (w + 1) r / 8) (TPW = r / 128 MMA row tiles).
// Per 32-key tile: the next tile's rows are in flight (cp.async) while this one computes; its cells are read one tile
// ahead and its mask values / s_g are loaded before and stored after the score MMAs. 5 block barriers per tile.
// EX: near-fp32 products from f16 MMAs by hi/lo splitting. The latent values (exact fp32 dequant) and P are split as
// x = hi + lo, products hi.hi + lo.hi + hi.lo (lo.lo dropped, ~2^-22 relative); q~ is split too when its fragments
// fit in registers (QLO: up to 16 fragments per lane), otherwise q~ alone is rounded to f16. P is scaled by 2^12
// before splitting (exact; it keeps the lo halves of small weights out of f16 subnormals) and the partials are scaled
// back. The rope term is fp32 (j ascending) and read straight from the staged codes.
static constexpr float MSA_PSCALE = 4096.0f;

template <int TPW, int NT, bool EX>
static __global__ void __launch_bounds__(MSA_THREADS, 1) k_mallard_sparse_attn(const mallard_attn_args a) {
    constexpr bool QLO = EX && TPW*NT <= 16;
    extern __shared__ __align__(16) uint8_t msa_sm[];
    const int row = blockIdx.y, split = blockIdx.x;
    const int H = a.H, G = a.G, rot = a.rot, r = a.r;
    const int hpg = H / G;
    const msa_smem L = msa_layout((r + G*rot)/32*MSA_Q4, H, G, rot, NT);
    uint8_t * s_rec   = msa_sm + L.off_rec;
    float   * s_part  = reinterpret_cast<float *>(msa_sm + L.off_part);
    __half  * s_pt    = reinterpret_cast<__half *>(msa_sm + L.off_pt);
    float   * s_ptf   = reinterpret_cast<float *>(msa_sm + L.off_pt);   // EX: P * MSA_PSCALE in fp32
    float   * s_qr    = reinterpret_cast<float *>(msa_sm + L.off_qr);
    float   * s_m     = reinterpret_cast<float *>(msa_sm + L.off_m);
    float   * s_l     = reinterpret_cast<float *>(msa_sm + L.off_l);
    float   * s_alpha = reinterpret_cast<float *>(msa_sm + L.off_alpha);
    int     * s_slot  = reinterpret_cast<int *>(msa_sm + L.off_slot);
    float   * s_sg    = reinterpret_cast<float *>(msa_sm + L.off_sg);
    float   * s_mv    = reinterpret_cast<float *>(msa_sm + L.off_mv);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, t4 = lane & 3;
    const int k_begin = split*a.keys_per_split;
    const int k_end   = min(a.n_keys, k_begin + a.keys_per_split);
    const int npad    = L.npad;
    const int pld     = L.pld;
    const int rld     = L.rec_ld;
    const long long part_base = (static_cast<long long>(row)*a.n_splits + split)*H;

    if (k_begin >= k_end) {
        for (int h = tid; h < H; h += MSA_THREADS) {
            a.part_ml[(part_base + h)*2 + 0] = -INFINITY;
            a.part_ml[(part_base + h)*2 + 1] = 0.0f;
        }
        return;
    }

    const int32_t * kidx = a.idx + row*a.idx_ld;
    const char    * mrow = a.mask + row*a.m_nb1;
    const int nvec    = L.rec_bytes / 16;
    const int nc      = (r / 32)*MSA_Q4;   // latent bytes
    const int rb_per_group = rot / 32;
    const float scale = a.scale;
    const int n_tiles = (k_end - k_begin + MSA_KT - 1) / MSA_KT;

    // thread tid < MSA_KT owns key tid of every tile: its cell (-1 past the split), mask value and s_g
    auto key_cell = [&](const int tile) -> int {
        const int j = k_begin + tile*MSA_KT + tid;
        return tile < n_tiles && j < k_end ? kidx[j] : -1;
    };
    auto load_meta = [&](const int cell, float & mv, float (&sg)[MSA_MAX_G]) {
        mv = -INFINITY;
#pragma unroll
        for (int g = 0; g < MSA_MAX_G; ++g) {
            sg[g] = 0.0f;
        }
        if (cell >= 0) {
            mv = a.mask_f16 ? __half2float(reinterpret_cast<const half *>(mrow)[cell]) : reinterpret_cast<const float *>(mrow)[cell];
            const float * sp = reinterpret_cast<const float *>(a.s + static_cast<long long>(cell)*a.s_nb1);
#pragma unroll
            for (int g = 0; g < MSA_MAX_G; ++g) {
                if (g < G) {
                    sg[g] = sp[g];
                }
            }
        }
    };
    auto store_meta = [&](const int buf, const float mv, const float (&sg)[MSA_MAX_G]) {
        s_mv[buf*MSA_KT + tid] = mv;
#pragma unroll
        for (int g = 0; g < MSA_MAX_G; ++g) {
            if (g < G) {
                s_sg[(buf*MSA_KT + tid)*G + g] = sg[g];
            }
        }
    };
    auto issue_rows = [&](const int buf) {
        uint8_t   * dst   = s_rec + static_cast<size_t>(buf)*MSA_KT*rld;
        const int * slots = s_slot + buf*MSA_KT;
        for (int v = tid; v < MSA_KT*nvec; v += MSA_THREADS) {
            const int kk = v / nvec, c = v - kk*nvec;
            const int slot = slots[kk];
            const char * src = slot >= 0 ? a.kv + static_cast<long long>(slot)*a.kv_nb1 + c*16 : a.kv;
            msa_cp_async16(dst + static_cast<size_t>(kk)*rld + c*16, src, slot >= 0);
        }
        msa_cp_async_commit();
    };

    // ---- prologue: tile 0's rows in flight while the query side is staged
    int cell_next = -1;
    int cell0     = -1;
    if (tid < MSA_KT) {
        cell0 = key_cell(0);
        s_slot[tid] = cell0;
        cell_next = key_cell(1);
    }
    __syncthreads();
    issue_rows(0);
    if (tid < MSA_KT) {
        float mv, sg[MSA_MAX_G];
        load_meta(cell0, mv, sg);
        store_meta(0, mv, sg);
    }

    // q rope lanes (fp32) and the running softmax state
    for (int e = tid; e < H*rot; e += MSA_THREADS) {
        const int h = e / rot, j = e - h*rot;
        s_qr[e] = reinterpret_cast<const float *>(a.q_rope + row*a.qr_nb1 + h*a.qr_nb2)[j];
    }
    for (int h = tid; h < npad; h += MSA_THREADS) {
        s_m[h]     = -INFINITY;
        s_l[h]     = 0.0f;
        s_alpha[h] = 1.0f;
    }

    // q~ as f16 B fragments of this warp's latent slice: tile t = warp * TPW + tt covers lanes [16 t, 16 t + 16);
    // b0 = (k 2 t4, 2 t4 + 1), b1 = (k 2 t4 + 8, + 9), n = head nt * 8 + gid
    uint32_t qb[TPW][NT][2];
    uint32_t qbl[QLO ? TPW : 1][QLO ? NT : 1][2];
#pragma unroll
    for (int tt = 0; tt < TPW; ++tt) {
        const int t = warp*TPW + tt;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h = nt*8 + gid;
            uint32_t h0 = 0u, h1 = 0u, l0 = 0u, l1 = 0u;
            if (h < H) {
                const float * qh = reinterpret_cast<const float *>(a.q_lat + row*a.ql_nb1 + h*a.ql_nb2) + t*16;
                msa_split_h2(qh[2*t4],     qh[2*t4 + 1], h0, l0);
                msa_split_h2(qh[2*t4 + 8], qh[2*t4 + 9], h1, l1);
            }
            qb[tt][nt][0] = h0;
            qb[tt][nt][1] = h1;
            if constexpr (QLO) {
                qbl[tt][nt][0] = l0;
                qbl[tt][nt][1] = l1;
            }
        }
    }
    float acc[TPW][NT][4];
#pragma unroll
    for (int tt = 0; tt < TPW; ++tt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[tt][nt][i] = 0.0f;
            }
        }
    }

    // rope work items: (key, group, head half)
    const int hsplit  = hpg % 2 == 0 ? 2 : 1;
    const int hper    = hpg / hsplit;
    const int n_items = MSA_KT*G*hsplit;

    for (int it = 0; it < n_tiles; ++it) {
        const int  cb   = it & 1, nb = cb ^ 1;
        const bool more = it + 1 < n_tiles;

        // ---- S1: the next tile's cells (its buffer's previous readers are done)
        int cell_n = -1;
        if (tid < MSA_KT && more) {
            cell_n = cell_next;
            s_slot[nb*MSA_KT + tid] = cell_n;
            cell_next = key_cell(it + 2);
        }
        __syncthreads();
        if (more) {
            issue_rows(nb);
            msa_cp_async_wait<1>();
        } else {
            msa_cp_async_wait<0>();
        }
        float mv_n = -INFINITY, sg_n[MSA_MAX_G] = {};
        if (tid < MSA_KT && more) {
            load_meta(cell_n, mv_n, sg_n);
        }
        __syncthreads(); // ---- S2: tile it is in shared memory

        const uint8_t * recs = s_rec + static_cast<size_t>(cb)*MSA_KT*rld;

        // ---- nope scores of this warp's latent slice, keys as M
#pragma unroll
        for (int km = 0; km < MSA_KT/16; ++km) {
            float sc[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sc[nt][i] = 0.0f;
                }
            }
            const uint8_t * recA = recs + static_cast<size_t>(km*16 + gid)*rld;
            const uint8_t * recB = recA + static_cast<size_t>(8)*rld;
#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                const int t = warp*TPW + tt;
                const int b = t >> 1, hi = t & 1;
                if constexpr (EX) {
                    const float2 v0 = msa_score_vals(recA, b, hi, 2*t4);
                    const float2 v1 = msa_score_vals(recB, b, hi, 2*t4);
                    const float2 v2 = msa_score_vals(recA, b, hi, 2*t4 + 8);
                    const float2 v3 = msa_score_vals(recB, b, hi, 2*t4 + 8);
                    uint32_t ah[4], al[4];
                    msa_split_h2(v0.x, v0.y, ah[0], al[0]);
                    msa_split_h2(v1.x, v1.y, ah[1], al[1]);
                    msa_split_h2(v2.x, v2.y, ah[2], al[2]);
                    msa_split_h2(v3.x, v3.y, ah[3], al[3]);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        msa_mma16816(sc[nt], ah, qb[tt][nt][0], qb[tt][nt][1]);
                        msa_mma16816(sc[nt], al, qb[tt][nt][0], qb[tt][nt][1]);
                        if constexpr (QLO) {
                            msa_mma16816(sc[nt], ah, qbl[tt][nt][0], qbl[tt][nt][1]);
                        }
                    }
                } else {
                    uint32_t af[4];
                    af[0] = msa_score_pair(recA, b, hi, 2*t4);
                    af[1] = msa_score_pair(recB, b, hi, 2*t4);
                    af[2] = msa_score_pair(recA, b, hi, 2*t4 + 8);
                    af[3] = msa_score_pair(recB, b, hi, 2*t4 + 8);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        msa_mma16816(sc[nt], af, qb[tt][nt][0], qb[tt][nt][1]);
                    }
                }
            }
            float * part = s_part + static_cast<size_t>(warp)*MSA_KT*pld;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int h0 = nt*8 + 2*t4;
                const int kA = km*16 + gid;
                *reinterpret_cast<float2 *>(part + kA*pld + h0)       = make_float2(sc[nt][0], sc[nt][1]);
                *reinterpret_cast<float2 *>(part + (kA + 8)*pld + h0) = make_float2(sc[nt][2], sc[nt][3]);
            }
        }
        if (tid < MSA_KT && more) {
            store_meta(nb, mv_n, sg_n);
        }
        __syncthreads(); // ---- S3

        // ---- logits per (key, group, head half): the rope dots (fp32, j ascending, codes read from the staged row),
        // the 8 nope slices summed in a fixed order, s_g, scale and the mask; written into slice 0 by the only owner
        for (int e = tid; e < n_items; e += MSA_THREADS) {
            const int kk = e % MSA_KT, rest = e / MSA_KT;
            const int g  = rest % G, hh = rest / G;
            const int h0 = g*hpg + hh*hper;
            const int ti = cb*MSA_KT + kk;
            if (s_slot[ti] < 0) {
                for (int i = 0; i < hper; ++i) {
                    s_part[kk*pld + h0 + i] = -INFINITY;
                }
                continue;
            }
            const uint8_t * rec = recs + static_cast<size_t>(kk)*rld;
            float rope[MSA_HPER_MAX];
#pragma unroll
            for (int i = 0; i < MSA_HPER_MAX; ++i) {
                rope[i] = 0.0f;
            }
            for (int rb = 0; rb < rb_per_group; ++rb) {
                const uint8_t * blk = rec + nc + (g*rb_per_group + rb)*MSA_Q4;
                const uint32_t dm = *reinterpret_cast<const uint32_t *>(blk);
                const float d = msa_half_bits(dm), m = msa_half_bits(dm >> 16);
                uint32_t w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = *reinterpret_cast<const uint32_t *>(blk + 4 + 4*i);
                }
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const uint32_t byte = (w[(j & 15) >> 2] >> (8*(j & 3))) & 0xffu;
                    const float kr = msa_q4_val(j < 16 ? (byte & 0xfu) : (byte >> 4), d, m);
                    const float * qr = s_qr + h0*rot + rb*32 + j;
#pragma unroll
                    for (int i = 0; i < MSA_HPER_MAX; ++i) {
                        if (i < hper) {
                            rope[i] = __fmaf_rn(qr[i*rot], kr, rope[i]);
                        }
                    }
                }
            }
            const float sg = s_sg[ti*G + g];
            const float mv = s_mv[ti];
#pragma unroll
            for (int i = 0; i < MSA_HPER_MAX; ++i) {
                if (i < hper) {
                    const int h = h0 + i;
                    float nope = 0.0f;
#pragma unroll
                    for (int w2 = 0; w2 < MSA_WARPS; ++w2) {
                        nope = __fadd_rn(nope, s_part[(w2*MSA_KT + kk)*pld + h]);
                    }
                    s_part[kk*pld + h] = __fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(sg, nope), rope[i]), scale), mv);
                }
            }
        }
        __syncthreads(); // ---- S4

        // ---- online softmax per head (warp per head, lane per key)
        for (int h = warp; h < npad; h += MSA_WARPS) {
            const float x    = h < H ? s_part[lane*pld + h] : -INFINITY;
            const float tmax = msa_warp_max(x);
            const float mo   = s_m[h];
            const float mn   = fmaxf(mo, tmax);
            float alpha = 1.0f, p = 0.0f;
            if (mn != -INFINITY) {
                alpha = expf(mo - mn);
                p     = expf(x - mn);
            }
            float ps;
            if constexpr (EX) {
                s_ptf[h*MSA_PT_LD + lane] = __fmul_rn(p, MSA_PSCALE);
                ps = msa_warp_sum(p);
            } else {
                const __half ph = __float2half_rn(p);
                s_pt[h*MSA_PT_LD + lane] = ph;
                ps = msa_warp_sum(__half2float(ph));
            }
            if (lane == 0) {
                s_l[h]     = __fadd_rn(__fmul_rn(s_l[h], alpha), ps);
                s_m[h]     = mn;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads(); // ---- S5

        // ---- o~^T[slice, head] = alpha * o~^T + c^T P, latent as M, keys as K
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float al0 = s_alpha[nt*8 + 2*t4], al1 = s_alpha[nt*8 + 2*t4 + 1];
#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                acc[tt][nt][0] *= al0;
                acc[tt][nt][1] *= al1;
                acc[tt][nt][2] *= al0;
                acc[tt][nt][3] *= al1;
            }
        }
#pragma unroll
        for (int ks = 0; ks < MSA_KT/16; ++ks) {
            const int kb = ks*16 + 2*t4;
            uint32_t bf[NT][2];
            uint32_t bfl[EX ? NT : 1][2];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if constexpr (EX) {
                    const float * pr = s_ptf + (nt*8 + gid)*MSA_PT_LD;
                    const float2 p0 = *reinterpret_cast<const float2 *>(pr + kb);
                    const float2 p8 = *reinterpret_cast<const float2 *>(pr + kb + 8);
                    msa_split_h2(p0.x, p0.y, bf[nt][0], bfl[nt][0]);
                    msa_split_h2(p8.x, p8.y, bf[nt][1], bfl[nt][1]);
                } else {
                    const __half * pr = s_pt + (nt*8 + gid)*MSA_PT_LD;
                    bf[nt][0] = *reinterpret_cast<const uint32_t *>(pr + kb);
                    bf[nt][1] = *reinterpret_cast<const uint32_t *>(pr + kb + 8);
                }
            }
            const uint8_t * r0 = recs + static_cast<size_t>(kb)*rld;
            const uint8_t * r1 = r0 + rld;
            const uint8_t * r8 = r0 + static_cast<size_t>(8)*rld;
            const uint8_t * r9 = r8 + rld;
#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                const int t = warp*TPW + tt;
                const int b = t >> 1, hi = t & 1;
                float a0, a8, b0, b8, c0, c8, d0, d8;
                msa_pv_vals(r0, b, hi, gid, a0, a8);
                msa_pv_vals(r1, b, hi, gid, b0, b8);
                msa_pv_vals(r8, b, hi, gid, c0, c8);
                msa_pv_vals(r9, b, hi, gid, d0, d8);
                if constexpr (EX) {
                    uint32_t ah[4], al[4];
                    msa_split_h2(a0, b0, ah[0], al[0]);
                    msa_split_h2(a8, b8, ah[1], al[1]);
                    msa_split_h2(c0, d0, ah[2], al[2]);
                    msa_split_h2(c8, d8, ah[3], al[3]);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        msa_mma16816(acc[tt][nt], ah, bf[nt][0], bf[nt][1]);
                        msa_mma16816(acc[tt][nt], al, bf[nt][0], bf[nt][1]);
                        msa_mma16816(acc[tt][nt], ah, bfl[nt][0], bfl[nt][1]);
                    }
                } else {
                    uint32_t af[4];
                    af[0] = msa_pack_h2(a0, b0);
                    af[1] = msa_pack_h2(a8, b8);
                    af[2] = msa_pack_h2(c0, d0);
                    af[3] = msa_pack_h2(c8, d8);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        msa_mma16816(acc[tt][nt], af, bf[nt][0], bf[nt][1]);
                    }
                }
            }
        }
    }

    // ---- unnormalised partials: o~ fragment rows = latent lanes 16 t + gid (+ 8), cols = heads nt * 8 + 2 t4 (+ 1)
    float * po = a.part_o + part_base*r;
    if constexpr (EX) {
#pragma unroll
        for (int tt = 0; tt < TPW; ++tt) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[tt][nt][i] = __fmul_rn(acc[tt][nt][i], 1.0f/MSA_PSCALE);
                }
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int h0 = nt*8 + 2*t4;
#pragma unroll
        for (int tt = 0; tt < TPW; ++tt) {
            const int ri = (warp*TPW + tt)*16 + gid;
            if (h0 < H) {
                po[static_cast<long long>(h0)*r + ri]     = acc[tt][nt][0];
                po[static_cast<long long>(h0)*r + ri + 8] = acc[tt][nt][2];
            }
            if (h0 + 1 < H) {
                po[static_cast<long long>(h0 + 1)*r + ri]     = acc[tt][nt][1];
                po[static_cast<long long>(h0 + 1)*r + ri + 8] = acc[tt][nt][3];
            }
        }
    }
    for (int h = tid; h < H; h += MSA_THREADS) {
        a.part_ml[(part_base + h)*2 + 0] = s_m[h];
        a.part_ml[(part_base + h)*2 + 1] = s_l[h];
    }
}

// ------------------------------------------------------------------------------------------------ read v2 (factorised)
// The q4_1 codes enter the MMAs as exact f16 integers and the block scales are applied around the products:
//   scores  q~ . c_k = sum_t d_kt (n_kt . q~_t) + m_kt sum(q~_t)          (t: 16-lane half block; keys as M)
//   o~      sum_k P_k c_k = sum_k (P_k d_kt) n_kt + sum_k P_k m_kt        (latent as M; B = P d per half block, and
//                                                                          the m term as an MMA with the tiles' m as rows)
// q~, the rope queries, P and P d are hi/lo f16 pairs, so every product is exact up to the dropped lo.lo term
// (~2^-22) and the error is fp32 accumulation. The rope dots are MMAs too: each warp owns latent half blocks and rope
// half blocks (B = the head's rope query where its group owns the block, else 0); a warp's latent part is scaled by
// s_g before its rope part is added, and the 8 warp partials are summed in a fixed order by the softmax.

static constexpr int MSA2_TPR_MAX = 2; // rope half blocks per warp (G rot = 128 or 256)

struct msa2_smem {
    int    rec_ld, npad, pld, n_tq;
    size_t off_rec, off_part, off_pt, off_q, off_m, off_l, off_alpha, off_slot, off_sg, off_mv, total;
};

static __host__ __device__ inline msa2_smem msa2_layout(const int rec_bytes, const int r, const int G, const int rot, const int nt) {
    msa2_smem s;
    s.rec_ld = (rec_bytes/16) % 2 == 0 ? rec_bytes + 16 : rec_bytes;
    s.npad   = nt*8;
    s.pld    = s.npad + 2;
    s.n_tq   = (r + G*rot)/16;
    size_t o = 0;
    s.off_rec   = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*s.rec_ld);
    s.off_part  = o; o = msa_align16(o + (size_t) MSA_WARPS*MSA_KT*s.pld*4);
    s.off_pt    = o; o = msa_align16(o + (size_t) s.npad*MSA_PT_LD*4);
    s.off_q     = o; o = msa_align16(o + (size_t) s.n_tq*s.npad*4);
    s.off_m     = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_l     = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_alpha = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_slot  = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*4);
    s.off_sg    = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*G*4);
    s.off_mv    = o; o = msa_align16(o + (size_t) MSA_STAGES*MSA_KT*4);
    s.total = o;
    return s;
}

// the (hi ? high : low) nibbles of bytes 0 and 2 of x as an exact f16 pair
static __device__ __forceinline__ uint32_t msa2_nib_h2(const uint32_t x, const int hi) {
    const uint32_t v = ((x >> (4*hi)) & 0x000f000fu) | 0x64006400u; // 1024 + n
    const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&v), __half2half2(__ushort_as_half(0x6400u)));
    return *reinterpret_cast<const uint32_t *>(&h);
}

// scores of keys (gid, gid + 8) against one half block: blkA / blkB = the keys' q4_1 blocks, B = (qh + ql) per head
// tile, sq = the tile's query sums per head
template <int NT, bool LO>
static __device__ __forceinline__ void msa2_score_tile(float (&sc)[NT][4], const uint8_t * blkA, const uint8_t * blkB,
        const int hi, const int t4, const uint32_t (&qh)[NT][2], const uint32_t (&ql)[NT][2], const float * sq) {
    const uint32_t dmA = *reinterpret_cast<const uint32_t *>(blkA);
    const uint32_t dmB = *reinterpret_cast<const uint32_t *>(blkB);
    const float dA = msa_half_bits(dmA), mA = msa_half_bits(dmA >> 16);
    const float dB = msa_half_bits(dmB), mB = msa_half_bits(dmB >> 16);
    uint32_t af[4];
    af[0] = msa2_nib_h2(__byte_perm(*reinterpret_cast<const uint16_t *>(blkA +  4 + 2*t4), 0u, 0x4140), hi);
    af[1] = msa2_nib_h2(__byte_perm(*reinterpret_cast<const uint16_t *>(blkB +  4 + 2*t4), 0u, 0x4140), hi);
    af[2] = msa2_nib_h2(__byte_perm(*reinterpret_cast<const uint16_t *>(blkA + 12 + 2*t4), 0u, 0x4140), hi);
    af[3] = msa2_nib_h2(__byte_perm(*reinterpret_cast<const uint16_t *>(blkB + 12 + 2*t4), 0u, 0x4140), hi);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float c[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        msa_mma16816(c, af, qh[nt][0], qh[nt][1]);
        if constexpr (LO) {
            msa_mma16816(c, af, ql[nt][0], ql[nt][1]);
        }
        const float2 Q = *reinterpret_cast<const float2 *>(sq + nt*8 + 2*t4);
        sc[nt][0] = __fmaf_rn(dA, c[0], __fmaf_rn(mA, Q.x, sc[nt][0]));
        sc[nt][1] = __fmaf_rn(dA, c[1], __fmaf_rn(mA, Q.y, sc[nt][1]));
        sc[nt][2] = __fmaf_rn(dB, c[2], __fmaf_rn(mB, Q.x, sc[nt][2]));
        sc[nt][3] = __fmaf_rn(dB, c[3], __fmaf_rn(mB, Q.y, sc[nt][3]));
    }
}

// grid (n_splits, n_rows); TPW latent half blocks per warp (r / 128), NT head tiles of 8
template <int TPW, int NT>
static __global__ void __launch_bounds__(MSA_THREADS, 1) k_mallard_sparse_attn2(const mallard_attn_args a) {
    constexpr bool QLO = TPW*NT <= 16; // q~ lo halves in registers
    extern __shared__ __align__(16) uint8_t msa_sm[];
    const int row = blockIdx.y, split = blockIdx.x;
    const int H = a.H, G = a.G, rot = a.rot, r = a.r;
    const int hpg = H / G;
    const int tpr = G*rot/128;
    const msa2_smem L = msa2_layout((r + G*rot)/32*MSA_Q4, r, G, rot, NT);
    uint8_t * s_rec   = msa_sm + L.off_rec;
    float   * s_part  = reinterpret_cast<float *>(msa_sm + L.off_part);
    float   * s_ptf   = reinterpret_cast<float *>(msa_sm + L.off_pt);   // P * MSA_PSCALE
    float   * s_q     = reinterpret_cast<float *>(msa_sm + L.off_q);    // [half block][head]: query sums
    float   * s_m     = reinterpret_cast<float *>(msa_sm + L.off_m);
    float   * s_l     = reinterpret_cast<float *>(msa_sm + L.off_l);
    float   * s_alpha = reinterpret_cast<float *>(msa_sm + L.off_alpha);
    int     * s_slot  = reinterpret_cast<int *>(msa_sm + L.off_slot);
    float   * s_sg    = reinterpret_cast<float *>(msa_sm + L.off_sg);
    float   * s_mv    = reinterpret_cast<float *>(msa_sm + L.off_mv);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, t4 = lane & 3;
    const int k_begin = split*a.keys_per_split;
    const int k_end   = min(a.n_keys, k_begin + a.keys_per_split);
    const int npad    = L.npad;
    const int pld     = L.pld;
    const int rld     = L.rec_ld;
    const long long part_base = (static_cast<long long>(row)*a.n_splits + split)*H;

    if (k_begin >= k_end) {
        for (int h = tid; h < H; h += MSA_THREADS) {
            a.part_ml[(part_base + h)*2 + 0] = -INFINITY;
            a.part_ml[(part_base + h)*2 + 1] = 0.0f;
        }
        return;
    }

    const int32_t * kidx = a.idx + row*a.idx_ld;
    const char    * mrow = a.mask + row*a.m_nb1;
    const int nvec    = (r + G*rot)/32*MSA_Q4/16; // 16-B chunks per record
    const int nlt     = r/16;                  // latent half blocks
    const float scale = a.scale;
    const int n_tiles = (k_end - k_begin + MSA_KT - 1) / MSA_KT;

    auto key_cell = [&](const int tile) -> int {
        const int j = k_begin + tile*MSA_KT + tid;
        return tile < n_tiles && j < k_end ? kidx[j] : -1;
    };
    auto load_meta = [&](const int cell, float & mv, float (&sg)[MSA_MAX_G]) {
        mv = -INFINITY;
#pragma unroll
        for (int g = 0; g < MSA_MAX_G; ++g) {
            sg[g] = 0.0f;
        }
        if (cell >= 0) {
            mv = a.mask_f16 ? __half2float(reinterpret_cast<const half *>(mrow)[cell]) : reinterpret_cast<const float *>(mrow)[cell];
            const float * sp = reinterpret_cast<const float *>(a.s + static_cast<long long>(cell)*a.s_nb1);
#pragma unroll
            for (int g = 0; g < MSA_MAX_G; ++g) {
                if (g < G) {
                    sg[g] = sp[g];
                }
            }
        }
    };
    auto store_meta = [&](const int buf, const float mv, const float (&sg)[MSA_MAX_G]) {
        s_mv[buf*MSA_KT + tid] = mv;
#pragma unroll
        for (int g = 0; g < MSA_MAX_G; ++g) {
            if (g < G) {
                s_sg[(buf*MSA_KT + tid)*G + g] = sg[g];
            }
        }
    };
    auto issue_rows = [&](const int buf) {
        uint8_t   * dst   = s_rec + static_cast<size_t>(buf)*MSA_KT*rld;
        const int * slots = s_slot + buf*MSA_KT;
        for (int v = tid; v < MSA_KT*nvec; v += MSA_THREADS) {
            const int kk = v / nvec, c = v - kk*nvec;
            const int slot = slots[kk];
            const char * src = slot >= 0 ? a.kv + static_cast<long long>(slot)*a.kv_nb1 + c*16 : a.kv;
            msa_cp_async16(dst + static_cast<size_t>(kk)*rld + c*16, src, slot >= 0);
        }
        msa_cp_async_commit();
    };

    // ---- prologue: tile 0's rows in flight while the query side is staged
    int cell_next = -1;
    int cell0     = -1;
    if (tid < MSA_KT) {
        cell0 = key_cell(0);
        s_slot[tid] = cell0;
        cell_next = key_cell(1);
    }
    __syncthreads();
    issue_rows(0);
    if (tid < MSA_KT) {
        float mv, sg[MSA_MAX_G];
        load_meta(cell0, mv, sg);
        store_meta(0, mv, sg);
    }
    for (int h = tid; h < npad; h += MSA_THREADS) {
        s_m[h]     = -INFINITY;
        s_l[h]     = 0.0f;
        s_alpha[h] = 1.0f;
    }

    // B fragments (hi / lo f16) of this warp's latent half blocks t = warp TPW + tt and rope half blocks
    // nlt + warp tpr + i: b0 = (k 2 t4, 2 t4 + 1), b1 = (k 2 t4 + 8, + 9), n = head nt * 8 + gid. The half block sums
    // of each head's query go to s_q (the 4 t4 lanes of a head hold the 16 values).
    uint32_t qb[TPW][NT][2], qbl[TPW][NT][2];
    uint32_t rqb[MSA2_TPR_MAX][NT][2], rqbl[MSA2_TPR_MAX][NT][2];
    auto stage_b = [&](const float * qp, const bool use, const int t, uint32_t (&hb)[2], uint32_t (&lb)[2], const int h) {
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (use) {
            v[0] = qp[2*t4];
            v[1] = qp[2*t4 + 1];
            v[2] = qp[2*t4 + 8];
            v[3] = qp[2*t4 + 9];
        }
        msa_split_h2(v[0], v[1], hb[0], lb[0]);
        msa_split_h2(v[2], v[3], hb[1], lb[1]);
        float sum = __fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3]));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
        if (t4 == 0 && h < npad) {
            s_q[t*npad + h] = sum;
        }
    };
#pragma unroll
    for (int tt = 0; tt < TPW; ++tt) {
        const int t = warp*TPW + tt;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h = nt*8 + gid;
            const float * qh = h < H ? reinterpret_cast<const float *>(a.q_lat + row*a.ql_nb1 + h*a.ql_nb2) + t*16 : nullptr;
            stage_b(qh, h < H, t, qb[tt][nt], qbl[tt][nt], h);
        }
    }
#pragma unroll
    for (int i = 0; i < MSA2_TPR_MAX; ++i) {
        const int tr = warp*tpr + i;           // rope half block
        const int g  = tr*16/rot, j0 = tr*16 - g*rot;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h = nt*8 + gid;
            const bool use = i < tpr && h < H && h/hpg == g;
            const float * qr = use ? reinterpret_cast<const float *>(a.q_rope + row*a.qr_nb1 + h*a.qr_nb2) + j0 : nullptr;
            if (i < tpr) {
                stage_b(qr, use, nlt + tr, rqb[i][nt], rqbl[i][nt], h);
            } else {
                rqb[i][nt][0] = rqb[i][nt][1] = rqbl[i][nt][0] = rqbl[i][nt][1] = 0u;
            }
        }
    }

    float acc[TPW][NT][4];
    float macc[NT][4]; // the m term: rows = this warp's half blocks (gid < TPW), cols = heads
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            macc[nt][i] = 0.0f;
#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                acc[tt][nt][i] = 0.0f;
            }
        }
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int  cb   = it & 1, nb = cb ^ 1;
        const bool more = it + 1 < n_tiles;

        // ---- S1: the next tile's cells (its buffer's previous readers are done)
        int cell_n = -1;
        if (tid < MSA_KT && more) {
            cell_n = cell_next;
            s_slot[nb*MSA_KT + tid] = cell_n;
            cell_next = key_cell(it + 2);
        }
        __syncthreads();
        if (more) {
            issue_rows(nb);
            msa_cp_async_wait<1>();
        } else {
            msa_cp_async_wait<0>();
        }
        float mv_n = -INFINITY, sg_n[MSA_MAX_G] = {};
        if (tid < MSA_KT && more) {
            load_meta(cell_n, mv_n, sg_n);
        }
        __syncthreads(); // ---- S2: tile it is in shared memory

        const uint8_t * recs = s_rec + static_cast<size_t>(cb)*MSA_KT*rld;

        // ---- this warp's score partials: s_g (latent) + rope, keys as M
#pragma unroll
        for (int km = 0; km < MSA_KT/16; ++km) {
            const int kA = km*16 + gid;
            const uint8_t * recA = recs + static_cast<size_t>(kA)*rld;
            const uint8_t * recB = recA + static_cast<size_t>(8)*rld;
            float sc[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sc[nt][i] = 0.0f;
                }
            }
#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                const int t = warp*TPW + tt;
                const int bo = (t >> 1)*MSA_Q4;
                msa2_score_tile<NT, QLO>(sc, recA + bo, recB + bo, t & 1, t4, qb[tt], qbl[tt], s_q + t*npad);
            }
            const float * sgA = s_sg + (cb*MSA_KT + kA)*G;
            const float * sgB = sgA + 8*G;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int g0 = min(nt*8 + 2*t4,     H - 1)/hpg;
                const int g1 = min(nt*8 + 2*t4 + 1, H - 1)/hpg;
                sc[nt][0] = __fmul_rn(sc[nt][0], sgA[g0]);
                sc[nt][1] = __fmul_rn(sc[nt][1], sgA[g1]);
                sc[nt][2] = __fmul_rn(sc[nt][2], sgB[g0]);
                sc[nt][3] = __fmul_rn(sc[nt][3], sgB[g1]);
            }
#pragma unroll
            for (int i = 0; i < MSA2_TPR_MAX; ++i) {
                if (i < tpr) {
                    const int t = nlt + warp*tpr + i;
                    const int bo = (t >> 1)*MSA_Q4;
                    msa2_score_tile<NT, true>(sc, recA + bo, recB + bo, t & 1, t4, rqb[i], rqbl[i], s_q + t*npad);
                }
            }
            float * part = s_part + static_cast<size_t>(warp)*MSA_KT*pld;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int h0 = nt*8 + 2*t4;
                *reinterpret_cast<float2 *>(part + kA*pld + h0)       = make_float2(sc[nt][0], sc[nt][1]);
                *reinterpret_cast<float2 *>(part + (kA + 8)*pld + h0) = make_float2(sc[nt][2], sc[nt][3]);
            }
        }
        if (tid < MSA_KT && more) {
            store_meta(nb, mv_n, sg_n);
        }
        __syncthreads(); // ---- S3

        // ---- logits (the 8 warp partials in order, scale, mask) and the online softmax: warp per head, lane per key
        for (int h = warp; h < npad; h += MSA_WARPS) {
            float x = -INFINITY;
            if (h < H) {
                float sum = 0.0f;
#pragma unroll
                for (int w2 = 0; w2 < MSA_WARPS; ++w2) {
                    sum = __fadd_rn(sum, s_part[(w2*MSA_KT + lane)*pld + h]);
                }
                x = __fadd_rn(__fmul_rn(sum, scale), s_mv[cb*MSA_KT + lane]);
            }
            const float tmax = msa_warp_max(x);
            const float mo   = s_m[h];
            const float mn   = fmaxf(mo, tmax);
            float alpha = 1.0f, p = 0.0f;
            if (mn != -INFINITY) {
                alpha = expf(mo - mn);
                p     = expf(x - mn);
            }
            s_ptf[h*MSA_PT_LD + lane] = __fmul_rn(p, MSA_PSCALE);
            const float ps = msa_warp_sum(p);
            if (lane == 0) {
                s_l[h]     = __fadd_rn(__fmul_rn(s_l[h], alpha), ps);
                s_m[h]     = mn;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads(); // ---- S4

        // ---- o~^T[slice, head] = alpha o~^T + n^T (P d) and the m term, latent as M, keys as K
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float al0 = s_alpha[nt*8 + 2*t4], al1 = s_alpha[nt*8 + 2*t4 + 1];
            macc[nt][0] *= al0;
            macc[nt][1] *= al1;
            macc[nt][2] *= al0;
            macc[nt][3] *= al1;
#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                acc[tt][nt][0] *= al0;
                acc[tt][nt][1] *= al1;
                acc[tt][nt][2] *= al0;
                acc[tt][nt][3] *= al1;
            }
        }
#pragma unroll
        for (int ks = 0; ks < MSA_KT/16; ++ks) {
            const int kb = ks*16 + 2*t4;
            float    pf[NT][4];
            uint32_t bf[NT][2], bfl[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float * pr = s_ptf + (nt*8 + gid)*MSA_PT_LD;
                const float2 p0 = *reinterpret_cast<const float2 *>(pr + kb);
                const float2 p8 = *reinterpret_cast<const float2 *>(pr + kb + 8);
                pf[nt][0] = p0.x; pf[nt][1] = p0.y; pf[nt][2] = p8.x; pf[nt][3] = p8.y;
                msa_split_h2(p0.x, p0.y, bf[nt][0], bfl[nt][0]);
                msa_split_h2(p8.x, p8.y, bf[nt][1], bfl[nt][1]);
            }
            const uint8_t * r0 = recs + static_cast<size_t>(kb)*rld;
            const uint8_t * r1 = r0 + rld;
            const uint8_t * r8 = r0 + static_cast<size_t>(8)*rld;
            const uint8_t * r9 = r8 + rld;

            // m term: A rows = this warp's half blocks (the block's m of keys kb, kb + 1 | kb + 8, kb + 9; exact f16)
            uint32_t am[4] = { 0u, 0u, 0u, 0u };
            if (gid < TPW) {
                const int mo = ((warp*TPW + gid) >> 1)*MSA_Q4 + 2;
                am[0] = __byte_perm(*reinterpret_cast<const uint16_t *>(r0 + mo), *reinterpret_cast<const uint16_t *>(r1 + mo), 0x5410);
                am[2] = __byte_perm(*reinterpret_cast<const uint16_t *>(r8 + mo), *reinterpret_cast<const uint16_t *>(r9 + mo), 0x5410);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                msa_mma16816(macc[nt], am, bf[nt][0],  bf[nt][1]);
                msa_mma16816(macc[nt], am, bfl[nt][0], bfl[nt][1]);
            }

#pragma unroll
            for (int tt = 0; tt < TPW; ++tt) {
                const int t  = warp*TPW + tt;
                const int hi = t & 1;
                const int bo = (t >> 1)*MSA_Q4;
                const float d0 = __half2float(*reinterpret_cast<const __half *>(r0 + bo));
                const float d1 = __half2float(*reinterpret_cast<const __half *>(r1 + bo));
                const float d8 = __half2float(*reinterpret_cast<const __half *>(r8 + bo));
                const float d9 = __half2float(*reinterpret_cast<const __half *>(r9 + bo));
                const uint8_t * c0 = r0 + bo + 4;
                const uint8_t * c1 = r1 + bo + 4;
                const uint8_t * c8 = r8 + bo + 4;
                const uint8_t * c9 = r9 + bo + 4;
                uint32_t af[4];
                af[0] = msa2_nib_h2(__byte_perm(c0[gid],     c1[gid],     0x5410), hi);
                af[1] = msa2_nib_h2(__byte_perm(c0[gid + 8], c1[gid + 8], 0x5410), hi);
                af[2] = msa2_nib_h2(__byte_perm(c8[gid],     c9[gid],     0x5410), hi);
                af[3] = msa2_nib_h2(__byte_perm(c8[gid + 8], c9[gid + 8], 0x5410), hi);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint32_t bh[2], bl[2];
                    msa_split_h2(__fmul_rn(pf[nt][0], d0), __fmul_rn(pf[nt][1], d1), bh[0], bl[0]);
                    msa_split_h2(__fmul_rn(pf[nt][2], d8), __fmul_rn(pf[nt][3], d9), bh[1], bl[1]);
                    msa_mma16816(acc[tt][nt], af, bh[0], bh[1]);
                    msa_mma16816(acc[tt][nt], af, bl[0], bl[1]);
                }
            }
        }
    }

    // ---- unnormalised partials: rows = latent lanes 16 t + gid (+ 8), cols = heads nt * 8 + 2 t4 (+ 1); the m term of
    // half block tt is in lane tt * 4 + t4
    float * po = a.part_o + part_base*r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int h0 = nt*8 + 2*t4;
#pragma unroll
        for (int tt = 0; tt < TPW; ++tt) {
            const float m0 = __shfl_sync(0xffffffffu, macc[nt][0], tt*4 + t4);
            const float m1 = __shfl_sync(0xffffffffu, macc[nt][1], tt*4 + t4);
            const int ri = (warp*TPW + tt)*16 + gid;
            if (h0 < H) {
                po[static_cast<long long>(h0)*r + ri]     = __fmul_rn(__fadd_rn(acc[tt][nt][0], m0), 1.0f/MSA_PSCALE);
                po[static_cast<long long>(h0)*r + ri + 8] = __fmul_rn(__fadd_rn(acc[tt][nt][2], m0), 1.0f/MSA_PSCALE);
            }
            if (h0 + 1 < H) {
                po[static_cast<long long>(h0 + 1)*r + ri]     = __fmul_rn(__fadd_rn(acc[tt][nt][1], m1), 1.0f/MSA_PSCALE);
                po[static_cast<long long>(h0 + 1)*r + ri + 8] = __fmul_rn(__fadd_rn(acc[tt][nt][3], m1), 1.0f/MSA_PSCALE);
            }
        }
    }
    for (int h = tid; h < H; h += MSA_THREADS) {
        a.part_ml[(part_base + h)*2 + 0] = s_m[h];
        a.part_ml[(part_base + h)*2 + 1] = s_l[h];
    }
}

// grid (n_rows, H, ceil(r / 256)): exp-weighted merge of the split partials (thread s < n_splits loads split s's
// (m, l); the weights are reduced in a fixed order)
static __global__ void __launch_bounds__(256) k_mallard_sparse_attn_reduce(const mallard_attn_args a) {
    __shared__ float s_w[MSA_MAX_SPLITS];
    __shared__ float s_l[MSA_MAX_SPLITS];
    __shared__ float s_red[8];
    __shared__ float s_inv;
    const int row = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int H = a.H, r = a.r, ns = a.n_splits;
    const long long base = static_cast<long long>(row)*ns*H;

    float m = -INFINITY, l = 0.0f;
    if (tid < ns) {
        const float2 ml = *reinterpret_cast<const float2 *>(a.part_ml + ((base + static_cast<long long>(tid)*H) + h)*2);
        m = ml.x;
        l = ml.y;
    }
    float M = l > 0.0f ? m : -INFINITY;
    M = msa_warp_max(M);
    if (lane == 0) {
        s_red[warp] = M;
    }
    __syncthreads();
    if (tid == 0) {
        float mm = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            mm = fmaxf(mm, s_red[w]);
        }
        s_red[0] = mm;
    }
    __syncthreads();
    M = s_red[0];
    if (tid < ns) {
        s_w[tid] = l > 0.0f ? expf(m - M) : 0.0f;
        s_l[tid] = l;
    }
    __syncthreads();
    if (tid == 0) {
        float Lsum = 0.0f;
        for (int s2 = 0; s2 < ns; ++s2) {
            Lsum = __fadd_rn(Lsum, __fmul_rn(s_w[s2], s_l[s2]));
        }
        s_inv = Lsum > 0.0f ? __frcp_rn(Lsum) : 0.0f;
    }
    __syncthreads();
    const float inv = s_inv;
    const int i = blockIdx.z*blockDim.x + tid;
    if (i >= r) {
        return;
    }
    const float * po = a.part_o + (base + h)*r + i;
    const long long stride = static_cast<long long>(H)*r;
    float acc = 0.0f;
#pragma unroll 8
    for (int s2 = 0; s2 < ns; ++s2) {
        const float w = s_w[s2];
        const float v = po[s2*stride];
        acc = w != 0.0f ? __fmaf_rn(w, v, acc) : acc;
    }
    a.out[(static_cast<long long>(h)*a.n_rows + row)*r + i] = __fmul_rn(acc, inv);
}

bool ggml_cuda_mallard_sparse_attn_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    const ggml_tensor * q_lat = dst->src[0];
    const ggml_tensor * kv    = dst->src[2];
    const ggml_tensor * s     = dst->src[3];
    const int64_t r   = q_lat->ne[0];
    const int64_t H   = q_lat->ne[2];
    const int64_t rot = dst->src[1]->ne[0];
    const int64_t G   = s->ne[0];
    if (kv->type != GGML_TYPE_Q4_1) {
        return false;
    }
    if (r % 128 != 0 || r > 1024 || (r/128 != 2 && r/128 != 3 && r/128 != 4 && r/128 != 5 && r/128 != 6 && r/128 != 8)) {
        return false;
    }
    if (H > 24 || G > MSA_MAX_G || H % G != 0 || rot % 32 != 0 || G*rot > 256) {
        return false;
    }
    const int64_t hpg = H / G;
    if ((hpg % 2 == 0 ? hpg/2 : hpg) > MSA_HPER_MAX) {
        return false;
    }
    const int64_t rec = (r + G*rot)/32*MSA_Q4;
    if (rec % 16 != 0 || kv->nb[1] % 16 != 0 || ((uintptr_t) kv->data) % 16 != 0) {
        return false;
    }
    const msa_smem L = msa_layout((int) rec, (int) H, (int) G, (int) rot, (int) ((H + 7)/8));
    return L.total <= 99*1024;
}

template <int TPW, int NT, bool EX>
static void mallard_sparse_attn_launch(const mallard_attn_args & a, const size_t smem, cudaStream_t stream) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    if (!attr_set[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_mallard_sparse_attn<TPW, NT, EX>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99*1024));
        attr_set[dev] = true;
    }
    k_mallard_sparse_attn<TPW, NT, EX><<<dim3(a.n_splits, a.n_rows), MSA_THREADS, smem, stream>>>(a);
}

template <int TPW, int NT>
static void mallard_sparse_attn2_launch(const mallard_attn_args & a, const size_t smem, cudaStream_t stream) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    if (!attr_set[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_mallard_sparse_attn2<TPW, NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99*1024));
        attr_set[dev] = true;
    }
    k_mallard_sparse_attn2<TPW, NT><<<dim3(a.n_splits, a.n_rows), MSA_THREADS, smem, stream>>>(a);
}

template <int TPW>
static void mallard_sparse_attn2_launch_nt(const mallard_attn_args & a, const size_t smem, cudaStream_t stream) {
    switch ((a.H + 7)/8) {
        case 1: mallard_sparse_attn2_launch<TPW, 1>(a, smem, stream); break;
        case 2: mallard_sparse_attn2_launch<TPW, 2>(a, smem, stream); break;
        case 3: mallard_sparse_attn2_launch<TPW, 3>(a, smem, stream); break;
        default: GGML_ABORT("mallard_sparse_attn: unsupported head count %d", a.H);
    }
}

// the dequantising read (v1) is the default. GGML_CUDA_MALLARD_ATTN_V2=1 selects the factorised read (v2) where it fits
// (G rot = 128 or 256 within the shared memory budget): about 1% faster on the A40, but noisier than v1 on long-context
// rows (MALLARD.md section 7)
static bool mallard_attn_v2_ok(const int r, const int H, const int G, const int rot) {
    static const bool v2 = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_ATTN_V2");
        return v && *v && atoi(v) != 0;
    }();
    if (!v2 || (G*rot != 128 && G*rot != 256)) {
        return false;
    }
    return msa2_layout((r + G*rot)/32*MSA_Q4, r, G, rot, (H + 7)/8).total <= 99*1024;
}

// GGML_CUDA_MALLARD_ATTN_F16=1: plain f16 products (q~, latent and P rounded to f16) instead of the hi/lo split
static bool mallard_attn_f16() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_ATTN_F16");
        return v && *v && atoi(v) != 0;
    }();
    return on;
}

template <int TPW>
static void mallard_sparse_attn_launch_nt(const mallard_attn_args & a, const size_t smem, cudaStream_t stream) {
    const bool ex = !mallard_attn_f16();
    switch ((a.H + 7)/8) {
        case 1: ex ? mallard_sparse_attn_launch<TPW, 1, true>(a, smem, stream) : mallard_sparse_attn_launch<TPW, 1, false>(a, smem, stream); break;
        case 2: ex ? mallard_sparse_attn_launch<TPW, 2, true>(a, smem, stream) : mallard_sparse_attn_launch<TPW, 2, false>(a, smem, stream); break;
        case 3: ex ? mallard_sparse_attn_launch<TPW, 3, true>(a, smem, stream) : mallard_sparse_attn_launch<TPW, 3, false>(a, smem, stream); break;
        default: GGML_ABORT("mallard_sparse_attn: unsupported head count %d", a.H);
    }
}

void ggml_cuda_mallard_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q_lat  = dst->src[0];
    const ggml_tensor * q_rope = dst->src[1];
    const ggml_tensor * kv     = dst->src[2];
    const ggml_tensor * s      = dst->src[3];
    const ggml_tensor * idx    = dst->src[4];
    const ggml_tensor * mask   = dst->src[5];

    GGML_ASSERT(ggml_is_contiguous(dst));

    mallard_attn_args a;
    a.r      = q_lat->ne[0];
    a.n_rows = q_lat->ne[1];
    a.H      = q_lat->ne[2];
    a.rot    = q_rope->ne[0];
    a.G      = s->ne[0];
    a.n_keys = idx->ne[0];
    memcpy(&a.scale, (const float *) dst->op_params + 0, sizeof(float));
    a.q_lat  = (const char *) q_lat->data;  a.ql_nb1 = q_lat->nb[1];  a.ql_nb2 = q_lat->nb[2];
    a.q_rope = (const char *) q_rope->data; a.qr_nb1 = q_rope->nb[1]; a.qr_nb2 = q_rope->nb[2];
    a.idx    = (const int32_t *) idx->data; a.idx_ld = idx->nb[1] / sizeof(int32_t);
    a.kv     = (const char *) kv->data;     a.kv_nb1 = kv->nb[1];
    a.s      = (const char *) s->data;      a.s_nb1  = s->nb[1];
    a.mask   = (const char *) mask->data;   a.m_nb1  = mask->nb[1]; a.mask_f16 = mask->type == GGML_TYPE_F16;
    a.out    = (float *) dst->data;

    // split plan: n_rows * n_splits covers the SMs once, every split holds >= MSA_MIN_KEYS keys
    static const int min_keys = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_ATTN_MIN_KEYS"); // tuning: keys per split at least (default 64)
        const int n = v && *v ? atoi(v) : 0;
        return n > 0 ? n : MSA_MIN_KEYS;
    }();
    const int sms = ggml_cuda_info().devices[ctx.device].nsm;
    int want = (sms + a.n_rows - 1) / a.n_rows;
    want = std::min(want, (a.n_keys + min_keys - 1) / min_keys);
    want = std::max(1, std::min(want, MSA_MAX_SPLITS));
    int kps = (a.n_keys + want - 1) / want;
    kps = (kps + MSA_KT - 1) / MSA_KT * MSA_KT;
    a.keys_per_split = kps;
    a.n_splits = (a.n_keys + kps - 1) / kps;

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> part_o (pool, (size_t) a.n_rows*a.n_splits*a.H*a.r);
    ggml_cuda_pool_alloc<float> part_ml(pool, (size_t) a.n_rows*a.n_splits*a.H*2);
    a.part_o  = part_o.get();
    a.part_ml = part_ml.get();

    cudaStream_t stream = ctx.stream();
    if (mallard_attn_v2_ok(a.r, a.H, a.G, a.rot)) {
        const size_t smem = msa2_layout((a.r + a.G*a.rot)/32*MSA_Q4, a.r, a.G, a.rot, (a.H + 7)/8).total;
        switch (a.r / 128) {
            case 2: mallard_sparse_attn2_launch_nt<2>(a, smem, stream); break;
            case 3: mallard_sparse_attn2_launch_nt<3>(a, smem, stream); break;
            case 4: mallard_sparse_attn2_launch_nt<4>(a, smem, stream); break;
            case 5: mallard_sparse_attn2_launch_nt<5>(a, smem, stream); break;
            case 6: mallard_sparse_attn2_launch_nt<6>(a, smem, stream); break;
            case 8: mallard_sparse_attn2_launch_nt<8>(a, smem, stream); break;
            default: GGML_ABORT("mallard_sparse_attn: unsupported rank %d", a.r);
        }
        CUDA_CHECK(cudaGetLastError());
        k_mallard_sparse_attn_reduce<<<dim3(a.n_rows, a.H, (a.r + 255)/256), 256, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const msa_smem L = msa_layout((a.r + a.G*a.rot)/32*MSA_Q4, a.H, a.G, a.rot, (a.H + 7)/8);
    switch (a.r / 128) {
        case 2: mallard_sparse_attn_launch_nt<2>(a, L.total, stream); break;
        case 3: mallard_sparse_attn_launch_nt<3>(a, L.total, stream); break;
        case 4: mallard_sparse_attn_launch_nt<4>(a, L.total, stream); break;
        case 5: mallard_sparse_attn_launch_nt<5>(a, L.total, stream); break;
        case 6: mallard_sparse_attn_launch_nt<6>(a, L.total, stream); break;
        case 8: mallard_sparse_attn_launch_nt<8>(a, L.total, stream); break;
        default: GGML_ABORT("mallard_sparse_attn: unsupported rank %d", a.r);
    }
    CUDA_CHECK(cudaGetLastError());
    k_mallard_sparse_attn_reduce<<<dim3(a.n_rows, a.H, (a.r + 255)/256), 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// ================================================================================================ key-norm scale chain
// The key side's s_g = exp(-0.5 log(mean(k_pre^2) + eps)) and k^R s_g w as one kernel, matched in the graph as
// [cpy f32 -> bf16 -> cpy f32 ->] sqr -> mean -> scale -> log -> scale -> exp -> mul(x, s) -> mul(., w). Every step is
// the operation its own kernel does (the square rounded before the sum, mean's row reduction with its block size and
// order, the scale kernel's fma, the same logf / expf, two rounded products), so the outputs are the same bits.

template <bool BF16>
static __global__ void k_mallard_knorm(const float * GGML_CUDA_RESTRICT kd, const int ncols,
        const float * GGML_CUDA_RESTRICT x, const int64_t x_s1, const int64_t x_s2, const int G, const int nrot,
        const float * GGML_CUDA_RESTRICT w, float * GGML_CUDA_RESTRICT s_out, float * GGML_CUDA_RESTRICT y,
        const float sc0, const float b0, const float sc1, const float b1) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    ggml_cuda_pdl_sync();

    // reduce_rows_f32<true> over the squares
    constexpr int num_unroll = 8;
    float sum_temp[num_unroll] = { 0.0f };
    for (int i = col; i < ncols;) {
        float temp[num_unroll];
#pragma unroll
        for (int j = 0; j < num_unroll; ++j) {
            float v = 0.0f;
            if (i < ncols) {
                v = kd[(int64_t) row*ncols + i];
                if constexpr (BF16) {
                    v = ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(v));
                }
                v = __fmul_rn(v, v);
            }
            temp[j] = v;
            i += blockDim.x;
        }
#pragma unroll
        for (int j = 0; j < num_unroll; ++j) {
            sum_temp[j] += temp[j];
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < num_unroll; ++j) {
        sum += sum_temp[j];
    }
    __shared__ float shared_vals[32];
    sum = block_reduce<block_reduce_method::SUM>(sum, shared_vals);

    const float mean = sum / ncols;
    const float s    = expf(__fmaf_rn(sc1, logf(__fmaf_rn(sc0, mean, b0)), b1));
    if (col == 0) {
        s_out[row] = s;
    }
    const int g = row % G, t = row / G;
    const float * xr = x + t*x_s2 + g*x_s1;
    for (int j = col; j < nrot; j += blockDim.x) {
        y[(int64_t) row*nrot + j] = __fmul_rn(__fmul_rn(xr[j], s), w[j]);
    }
}

void ggml_cuda_mallard_knorm(ggml_backend_cuda_context & ctx, const ggml_tensor * kd, const int ncols, const bool bf16,
        const float sc0, const float b0, const float sc1, const float b1,
        const ggml_tensor * x, const ggml_tensor * w, ggml_tensor * s_out, ggml_tensor * y) {
    const int nrows = (int) (ggml_nelements(kd) / ncols);
    const int G     = (int) x->ne[1];
    const int nrot  = (int) x->ne[0];
    GGML_ASSERT(ggml_nelements(s_out) == nrows && ggml_nelements(y) == (int64_t) nrows*nrot);

    // mean's block size for these rows
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int bs  = nrows / nsm < 2 ? 512 : (ncols < 1024 ? 32 : 128);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(nrows), dim3(bs), 0, ctx.stream());
    auto kernel = bf16 ? k_mallard_knorm<true> : k_mallard_knorm<false>;
    ggml_cuda_kernel_launch(kernel, lp, (const float *) kd->data, ncols,
            (const float *) x->data, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)), G, nrot,
            (const float *) w->data, (float *) s_out->data, (float *) y->data, sc0, b0, sc1, b1);
}
