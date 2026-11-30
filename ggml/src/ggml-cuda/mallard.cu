// Obit Mallard decode kernels.
//
// GGML_OP_MALLARD_INDEXER_TOPK: the DSA lightning-indexer score of every cached key for a few query rows, read straight
// from the q8_0 (or f32 / f16) indexer key cache, then a radix top-k select per row.
//   score kernel  one thread per key. A CTA stages its keys' records with 16-B loads into padded shared memory and
//                 scores them for every query row (four rows per pass), so the rows of a small batch (speculative
//                 verify) share one read of the cache. Per (row, head, key) the dot is an fp32 fma chain over the d
//                 lanes in order with k = fp16(d_b) * code (exact in fp32), then the ReLU'd heads are summed in head
//                 order and the mask is added. The CPU op does the same operations in the same order: same bits.
//   top-k kernel  a row is split over co-resident CTAs (cooperative launch) that meet at barriers in global memory:
//                 three 11/11/10-bit histogram passes over the order keys find the k-th value v_k exactly, then every
//                 CTA emits its keys above v_k plus the first (lowest-cell) keys equal to v_k, in cell order. -0.0 is
//                 mapped to +0.0 first, so equal scores have equal keys.
//
// GGML_OP_MALLARD_SPARSE_ATTN: the absorbed MLA read over the k selected cells of each query row. One CTA per (split,
// row), 8 warps, 32-key tiles: the raw q4_1 rows [c | k_rope] are gathered with 16-B loads, the latent is dequantised
// straight into f16 MMA fragments (keys as M for the scores, the latent as M for o~ += c^T P), the rope keys in fp32,
// an fp32 online softmax per head; split partials are merged by a second kernel.

#include "mallard.cuh"
#include "convert.cuh"

#include <climits>
#include <cstdlib>

// ================================================================================================ indexer score

static constexpr int MIX_KW   = 128; // keys per score CTA (= threads)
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

template <int D, int H, int NR>
static __device__ __forceinline__ void mix_dot_q8_0(const uint32_t * __restrict__ w, const float * __restrict__ s_q,
                                                    float (&acc)[NR][H]) {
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
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    const float4 qv = *reinterpret_cast<const float4 *>(s_q + (rr*H + h)*D + i);
                    float a = acc[rr][h];
                    a = __fmaf_rn(qv.x, kf[0], a);
                    a = __fmaf_rn(qv.y, kf[1], a);
                    a = __fmaf_rn(qv.z, kf[2], a);
                    a = __fmaf_rn(qv.w, kf[3], a);
                    acc[rr][h] = a;
                }
            }
        }
    }
}

static __device__ __forceinline__ float mix_mask(const char * mask, const int64_t m_nb1, const int mask_f16,
                                                 const int row, const int key) {
    const char * p = mask + row*m_nb1;
    return mask_f16 ? __half2float(reinterpret_cast<const half *>(p)[key]) : reinterpret_cast<const float *>(p)[key];
}

template <int H, int NR>
static __device__ __forceinline__ void mix_store(const float (&acc)[NR][H], const int rp, const int key, const int n_kv,
                                                 const char * mask, const int64_t m_nb1, const int mask_f16,
                                                 float * __restrict__ scores) {
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        float I = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            I = __fadd_rn(I, acc[rr][h] > 0.0f ? acc[rr][h] : 0.0f);
        }
        I = __fadd_rn(I, mix_mask(mask, m_nb1, mask_f16, rp + rr, key));
        scores[(int64_t) (rp + rr)*n_kv + key] = I;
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

template <int D, int H>
static __global__ void __launch_bounds__(MIX_KW) k_mallard_ix_score_q8_0(
        const char * __restrict__ k, const int64_t k_nb2, const int n_kv,
        const char * __restrict__ q, const int64_t q_nb1, const int64_t q_nb2, const int n_rows,
        const char * __restrict__ mask, const int64_t m_nb1, const int mask_f16,
        float * __restrict__ scores) {
    constexpr int RB = D/32*34;      // record bytes
    constexpr int RW = RB/4;         // record words
    constexpr int SW = RW | 1;       // padded smem stride (odd: conflict-free thread-per-key reads)
    constexpr int NV = (RW + 3)/4;   // 16-B vectors per thread when staging

    extern __shared__ uint32_t mix_smem[];
    uint32_t * s_rec = mix_smem;
    float    * s_q   = reinterpret_cast<float *>(mix_smem + MIX_KW*SW);

    const int tid = threadIdx.x;
    const int s0  = blockIdx.x*MIX_KW;
    const int nk  = min(MIX_KW, n_kv - s0);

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

    const int key = s0 + tid;
    for (int rp = 0; rp < n_rows; rp += MIX_ROWS) {
        const int nr = min(MIX_ROWS, n_rows - rp);
        __syncthreads(); // staging done / the previous pass's q reads done
        mix_stage_q<H>(s_q, q, q_nb1, q_nb2, D, rp, nr);
        __syncthreads();
        if (tid >= nk) {
            continue;
        }
        const uint32_t * w = s_rec + tid*SW;
        switch (nr) {
            case 1: { float acc[1][H] = {}; mix_dot_q8_0<D, H, 1>(w, s_q, acc); mix_store<H, 1>(acc, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
            case 2: { float acc[2][H] = {}; mix_dot_q8_0<D, H, 2>(w, s_q, acc); mix_store<H, 2>(acc, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
            case 3: { float acc[3][H] = {}; mix_dot_q8_0<D, H, 3>(w, s_q, acc); mix_store<H, 3>(acc, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
            default:{ float acc[4][H] = {}; mix_dot_q8_0<D, H, 4>(w, s_q, acc); mix_store<H, 4>(acc, rp, key, n_kv, mask, m_nb1, mask_f16, scores); } break;
        }
    }
}

// f32 / f16 key caches (the exact and fp8emu parity modes): one thread per key, its row read from global memory
template <int H, typename T>
static __global__ void __launch_bounds__(MIX_KW) k_mallard_ix_score_gen(
        const char * __restrict__ k, const int64_t k_nb2, const int n_kv, const int D,
        const char * __restrict__ q, const int64_t q_nb1, const int64_t q_nb2, const int n_rows,
        const char * __restrict__ mask, const int64_t m_nb1, const int mask_f16,
        float * __restrict__ scores) {
    extern __shared__ uint32_t mix_smem[];
    float * s_q = reinterpret_cast<float *>(mix_smem);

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
    if ((size_t) MIX_ROWS*H*D*sizeof(float) > 32*1024) {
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
        const int n_rows, const char * md, const int64_t m_nb1, const int m_f16, float * scores) {
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    if (!attr_set[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_mallard_ix_score_q8_0<D, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96*1024));
        attr_set[dev] = true;
    }
    k_mallard_ix_score_q8_0<D, H><<<grid, MIX_KW, smem, stream>>>(kd, k_nb2, n_kv, qd, q_nb1, q_nb2, n_rows, md, m_nb1, m_f16, scores);
}

template <int H>
static void mallard_ix_score_launch(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * mask, float * scores,
                                    cudaStream_t stream) {
    const int     D      = q->ne[0];
    const int     n_rows = q->ne[2];
    const int     n_kv   = k->ne[2];
    const int     m_f16  = mask->type == GGML_TYPE_F16;
    const dim3    grid((n_kv + MIX_KW - 1) / MIX_KW);
    const size_t  smem_q = (size_t) MIX_ROWS*H*D*sizeof(float);

    const char * kd = (const char *) k->data;
    const char * qd = (const char *) q->data;
    const char * md = (const char *) mask->data;

    if (k->type == GGML_TYPE_Q8_0) {
        const size_t smem = (size_t) MIX_KW*((D/32*34/4) | 1)*sizeof(uint32_t) + smem_q;
        switch (D) {
            case  64: mallard_ix_score_q8_0_launch< 64, H>(grid, smem, stream, kd, k->nb[2], n_kv, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores); break;
            case 128: mallard_ix_score_q8_0_launch<128, H>(grid, smem, stream, kd, k->nb[2], n_kv, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores); break;
            case 256: mallard_ix_score_q8_0_launch<256, H>(grid, smem, stream, kd, k->nb[2], n_kv, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores); break;
            default: GGML_ABORT("mallard_indexer_topk: unsupported head size %d", D);
        }
    } else if (k->type == GGML_TYPE_F32) {
        k_mallard_ix_score_gen<H, float><<<grid, MIX_KW, smem_q, stream>>>(kd, k->nb[2], n_kv, D, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores);
    } else {
        k_mallard_ix_score_gen<H, half><<<grid, MIX_KW, smem_q, stream>>>(kd, k->nb[2], n_kv, D, qd, q->nb[1], q->nb[2], n_rows, md, mask->nb[1], m_f16, scores);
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

    ggml_cuda_pool_alloc<float> scores(pool, (size_t) n_rows*n_kv);

    switch (H) {
        case 1: mallard_ix_score_launch<1>(q, k, mask, scores.get(), stream); break;
        case 2: mallard_ix_score_launch<2>(q, k, mask, scores.get(), stream); break;
        case 4: mallard_ix_score_launch<4>(q, k, mask, scores.get(), stream); break;
        case 8: mallard_ix_score_launch<8>(q, k, mask, scores.get(), stream); break;
        default: GGML_ABORT("mallard_indexer_topk: unsupported head count %d", H);
    }

    const int cap = mallard_topk_capacity(ctx.device);
    GGML_ASSERT(cap > 0);
    int cpr = mallard_topk_cpr(n_rows, n_kv, cap);
    cpr = std::min(cpr, MTK_CPR_MAX);
    const int rows_per_launch = std::min(n_rows, std::max(1, cap / cpr));

    ggml_cuda_pool_alloc<unsigned> ws(pool, (size_t) rows_per_launch*MTK_WS_ROW);
    int * out = (int *) dst->data;
    const int64_t out_ld = dst->nb[1] / sizeof(int32_t);

    const float * sp = scores.get();
    int64_t ld = n_kv;
    unsigned * wsp = ws.get();
    int kk = top_k;
    int n = n_kv;
    for (int row0 = 0; row0 < n_rows; row0 += rows_per_launch) {
        const int nr = std::min(n_rows - row0, rows_per_launch);
        CUDA_CHECK(cudaMemsetAsync(wsp, 0, (size_t) nr*MTK_WS_ROW*sizeof(unsigned), stream));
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

struct msa_smem {
    int    rec_bytes, gr, npad;
    size_t off_rec, off_kr, off_part, off_pt, off_qr, off_m, off_l, off_alpha, off_slot, off_sg, off_mv, total;
};

static __host__ __device__ inline size_t msa_align16(const size_t v) {
    return (v + 15) & ~static_cast<size_t>(15);
}

static __host__ __device__ inline msa_smem msa_layout(const int rec_bytes, const int H, const int G, const int rot, const int nt) {
    msa_smem s;
    s.rec_bytes = rec_bytes;
    s.gr   = G*rot;
    s.npad = nt*8;
    size_t o = 0;
    s.off_rec   = o; o = msa_align16(o + (size_t) MSA_KT*rec_bytes);
    s.off_kr    = o; o = msa_align16(o + (size_t) MSA_KT*s.gr*4);
    s.off_part  = o; o = msa_align16(o + (size_t) MSA_WARPS*MSA_KT*s.npad*4);
    s.off_pt    = o; o = msa_align16(o + (size_t) s.npad*MSA_KT*4);  // f16 P, or fp32 P (EX)
    s.off_qr    = o; o = msa_align16(o + (size_t) H*rot*4);
    s.off_m     = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_l     = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_alpha = o; o = msa_align16(o + (size_t) s.npad*4);
    s.off_slot  = o; o = msa_align16(o + (size_t) MSA_KT*8);
    s.off_sg    = o; o = msa_align16(o + (size_t) MSA_KT*G*4);
    s.off_mv    = o; o = msa_align16(o + (size_t) MSA_KT*4);
    s.total = o;
    return s;
}

// grid (n_splits, n_rows). Warp w owns the latent slice [w r / 8, (w + 1) r / 8) (TPW = r / 128 MMA row tiles).
// EX: near-fp32 products from f16 MMAs by hi/lo splitting. The latent values (exact fp32 dequant) and P are split as
// x = hi + lo, products hi.hi + lo.hi + hi.lo (lo.lo dropped, ~2^-22 relative); q~ is split too when its fragments
// fit in registers (QLO), otherwise q~ alone is rounded to f16. P is scaled by 2^12 before splitting (exact; it keeps
// the lo halves of small weights out of f16 subnormals) and the partials are scaled back.
static constexpr float MSA_PSCALE = 4096.0f;

template <int TPW, int NT, bool EX>
static __global__ void __launch_bounds__(MSA_THREADS, 1) k_mallard_sparse_attn(const mallard_attn_args a) {
    constexpr bool QLO = EX && TPW*NT <= 8;
    extern __shared__ __align__(16) uint8_t msa_sm[];
    const int row = blockIdx.y, split = blockIdx.x;
    const int H = a.H, G = a.G, rot = a.rot, r = a.r;
    const int hpg = H / G;
    const msa_smem L = msa_layout((r + G*rot)/32*MSA_Q4, H, G, rot, NT);
    uint8_t   * s_rec   = msa_sm + L.off_rec;
    float     * s_kr    = reinterpret_cast<float *>(msa_sm + L.off_kr);
    float     * s_part  = reinterpret_cast<float *>(msa_sm + L.off_part);
    __half    * s_pt    = reinterpret_cast<__half *>(msa_sm + L.off_pt);
    float     * s_ptf   = reinterpret_cast<float *>(msa_sm + L.off_pt);   // EX: P * MSA_PSCALE in fp32
    float     * s_qr    = reinterpret_cast<float *>(msa_sm + L.off_qr);
    float     * s_m     = reinterpret_cast<float *>(msa_sm + L.off_m);
    float     * s_l     = reinterpret_cast<float *>(msa_sm + L.off_l);
    float     * s_alpha = reinterpret_cast<float *>(msa_sm + L.off_alpha);
    long long * s_slot  = reinterpret_cast<long long *>(msa_sm + L.off_slot);
    float     * s_sg    = reinterpret_cast<float *>(msa_sm + L.off_sg);
    float     * s_mv    = reinterpret_cast<float *>(msa_sm + L.off_mv);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, t4 = lane & 3;
    const int k_begin = split*a.keys_per_split;
    const int k_end   = min(a.n_keys, k_begin + a.keys_per_split);
    const int npad    = L.npad;
    const long long part_base = (static_cast<long long>(row)*a.n_splits + split)*H;

    if (k_begin >= k_end) {
        for (int h = tid; h < H; h += MSA_THREADS) {
            a.part_ml[(part_base + h)*2 + 0] = -INFINITY;
            a.part_ml[(part_base + h)*2 + 1] = 0.0f;
        }
        return;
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

    const int32_t * kidx = a.idx + row*a.idx_ld;
    const int nvec = L.rec_bytes / 16;
    const int nc   = (r / 32)*MSA_Q4;   // latent bytes
    const int rb_per_group = rot / 32;
    const float scale = a.scale;

    for (int k0 = k_begin; k0 < k_end; k0 += MSA_KT) {
        // ---- 1. cells, scales and mask values of the tile's keys, then the raw rows
        if (tid < MSA_KT) {
            const int j = k0 + tid;
            long long slot = -1;
            float mv = -INFINITY;
            if (j < k_end) {
                slot = kidx[j];
                const char * mp = a.mask + row*a.m_nb1;
                mv = a.mask_f16 ? __half2float(reinterpret_cast<const half *>(mp)[slot]) : reinterpret_cast<const float *>(mp)[slot];
                for (int g = 0; g < G; ++g) {
                    s_sg[tid*G + g] = reinterpret_cast<const float *>(a.s + slot*a.s_nb1)[g];
                }
            }
            s_slot[tid] = slot;
            s_mv[tid]   = mv;
        }
        __syncthreads();
        for (int v = tid; v < MSA_KT*nvec; v += MSA_THREADS) {
            const int kk = v / nvec, c = v - kk*nvec;
            const long long slot = s_slot[kk];
            int4 val = make_int4(0, 0, 0, 0);
            if (slot >= 0) {
                val = __ldg(reinterpret_cast<const int4 *>(a.kv + slot*a.kv_nb1) + c);
            }
            reinterpret_cast<int4 *>(s_rec + static_cast<size_t>(kk)*L.rec_bytes)[c] = val;
        }
        __syncthreads();

        // ---- 2a. rope keys, fp32, [key][g * rot + j]
        for (int e = tid; e < MSA_KT*L.gr; e += MSA_THREADS) {
            const int kk = e / L.gr, j = e - kk*L.gr;
            const int g = j / rot, jj = j - g*rot;
            const uint8_t * blk = s_rec + static_cast<size_t>(kk)*L.rec_bytes + nc + (g*rb_per_group + jj/32)*MSA_Q4;
            const uint32_t dm = *reinterpret_cast<const uint32_t *>(blk);
            const int e32 = jj & 31;
            const uint32_t byte = blk[4 + (e32 & 15)];
            const uint32_t nib = e32 < 16 ? (byte & 0xfu) : (byte >> 4);
            s_kr[e] = msa_q4_val(nib, msa_half_bits(dm), msa_half_bits(dm >> 16));
        }
        // ---- 2b. nope scores of this warp's latent slice, keys as M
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
            const uint8_t * recA = s_rec + static_cast<size_t>(km*16 + gid)*L.rec_bytes;
            const uint8_t * recB = recA + static_cast<size_t>(8)*L.rec_bytes;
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
            float * part = s_part + static_cast<size_t>(warp)*MSA_KT*npad;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int h0 = nt*8 + 2*t4;
                const int kA = km*16 + gid;
                part[kA*npad + h0]           = sc[nt][0];
                part[kA*npad + h0 + 1]       = sc[nt][1];
                part[(kA + 8)*npad + h0]     = sc[nt][2];
                part[(kA + 8)*npad + h0 + 1] = sc[nt][3];
            }
        }
        __syncthreads();

        // ---- 3. logits: the 8 slices summed in a fixed order, scaled by s_g, plus the rope term, then the mask
        for (int e = tid; e < MSA_KT*H; e += MSA_THREADS) {
            const int kk = e / H, h = e - kk*H;
            float logit = -INFINITY;
            if (s_slot[kk] >= 0) {
                float nope = 0.0f;
#pragma unroll
                for (int w = 0; w < MSA_WARPS; ++w) {
                    nope = __fadd_rn(nope, s_part[(static_cast<size_t>(w)*MSA_KT + kk)*npad + h]);
                }
                const int g = h / hpg;
                const float sg = s_sg[kk*G + g];
                const float * qr = s_qr + h*rot;
                const float * kr = s_kr + static_cast<size_t>(kk)*L.gr + g*rot;
                float rope = 0.0f;
                for (int j = 0; j < rot; ++j) {
                    rope = __fmaf_rn(qr[j], kr[j], rope);
                }
                logit = __fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(sg, nope), rope), scale), s_mv[kk]);
            }
            s_part[static_cast<size_t>(kk)*npad + h] = logit; // slice 0's (kk, h): owned by this thread
        }
        __syncthreads();

        // ---- 4. online softmax per head (warp per head, lane per key)
        for (int h = warp; h < npad; h += MSA_WARPS) {
            const float x    = h < H ? s_part[static_cast<size_t>(lane)*npad + h] : -INFINITY;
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
                s_ptf[h*MSA_KT + lane] = __fmul_rn(p, MSA_PSCALE);
                ps = msa_warp_sum(p);
            } else {
                const __half ph = __float2half_rn(p);
                s_pt[h*MSA_KT + lane] = ph;
                ps = msa_warp_sum(__half2float(ph));
            }
            if (lane == 0) {
                s_l[h]     = __fadd_rn(__fmul_rn(s_l[h], alpha), ps);
                s_m[h]     = mn;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // ---- 5. o~^T[slice, head] = alpha * o~^T + c^T P, latent as M, keys as K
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
                    const float * pr = s_ptf + (nt*8 + gid)*MSA_KT;
                    msa_split_h2(pr[kb],     pr[kb + 1], bf[nt][0], bfl[nt][0]);
                    msa_split_h2(pr[kb + 8], pr[kb + 9], bf[nt][1], bfl[nt][1]);
                } else {
                    const __half * pr = s_pt + (nt*8 + gid)*MSA_KT;
                    bf[nt][0] = *reinterpret_cast<const uint32_t *>(pr + kb);
                    bf[nt][1] = *reinterpret_cast<const uint32_t *>(pr + kb + 8);
                }
            }
            const uint8_t * r0 = s_rec + static_cast<size_t>(kb)*L.rec_bytes;
            const uint8_t * r1 = r0 + L.rec_bytes;
            const uint8_t * r8 = r0 + static_cast<size_t>(8)*L.rec_bytes;
            const uint8_t * r9 = r8 + L.rec_bytes;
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
        __syncthreads();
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

// grid (n_rows, H, ceil(r / 256)): exp-weighted merge of the split partials
static __global__ void __launch_bounds__(256) k_mallard_sparse_attn_reduce(const mallard_attn_args a) {
    __shared__ float s_w[MSA_MAX_SPLITS];
    __shared__ float s_inv;
    const int row = blockIdx.x, h = blockIdx.y;
    const int H = a.H, r = a.r, ns = a.n_splits;
    const long long base = static_cast<long long>(row)*ns*H;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int s = 0; s < ns; ++s) {
            const float l = a.part_ml[((base + static_cast<long long>(s)*H) + h)*2 + 1];
            if (l > 0.0f) {
                M = fmaxf(M, a.part_ml[((base + static_cast<long long>(s)*H) + h)*2 + 0]);
            }
        }
        float Lsum = 0.0f;
        for (int s = 0; s < ns; ++s) {
            const float m = a.part_ml[((base + static_cast<long long>(s)*H) + h)*2 + 0];
            const float l = a.part_ml[((base + static_cast<long long>(s)*H) + h)*2 + 1];
            const float w = l > 0.0f ? expf(m - M) : 0.0f;
            s_w[s] = w;
            Lsum = __fadd_rn(Lsum, __fmul_rn(w, l));
        }
        s_inv = Lsum > 0.0f ? __frcp_rn(Lsum) : 0.0f;
    }
    __syncthreads();
    const float inv = s_inv;
    const int i = blockIdx.z*blockDim.x + threadIdx.x;
    if (i >= r) {
        return;
    }
    float acc = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) {
            acc = __fmaf_rn(w, a.part_o[((base + static_cast<long long>(s)*H) + h)*r + i], acc);
        }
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
    if (H > 24 || G > MSA_MAX_G || rot % 32 != 0 || G*rot > 256) {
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
    const int sms = ggml_cuda_info().devices[ctx.device].nsm;
    int want = (sms + a.n_rows - 1) / a.n_rows;
    want = std::min(want, (a.n_keys + MSA_MIN_KEYS - 1) / MSA_MIN_KEYS);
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
