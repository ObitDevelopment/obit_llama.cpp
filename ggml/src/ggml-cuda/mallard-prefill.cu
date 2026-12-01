// Obit Mallard prefill kernels: GGML_OP_MALLARD_SPARSE_ATTN for a ubatch of many query rows (prompt processing).
//
// ggml_cuda_mallard_sparse_attn hands ubatches of more than MALLARD_PF_MIN_ROWS rows to
// ggml_cuda_mallard_sparse_attn_prefill (below). The decode kernel splits each row's keys over CTAs and forms near-fp32
// products from hi/lo f16 pairs; with hundreds of rows there is enough parallelism across rows instead, so here one CTA
// (8 warps) runs one query row over all of its selected keys with plain f16 tensor-core operands and fp32 accumulation:
//
//   q~   = f16(scale q~)  (the row's H heads, the score MMA's N; warp w owns the latent slice [w r / 8, (w + 1) r / 8))
//   per tile of selected keys (cp.async'd raw q4_1 rows [c | k_rope] plus the key's s scalars):
//     c^   = the latent dequantised straight into f16 A fragments (HFMA2(q, d, m)), keys as the score MMA's M
//     rope = q_rope . k_rope on tensor cores: the exact f16 nibble codes against the fp32 query split into two f16
//            planes, then d (.) + m sum(q) per 32-block in fp32
//     l    = s_g (q~ . c^) + rope + mask                   (fixed-order fp32 sums of the warps' partials)
//     fp32 online softmax per head; P rounded to f16
//     o~  += c^T P   (the same A fragments transposed with movmatrix)
//   o~ /= sum P, written as f32 [r, n_rows, H]
//
// Two variants of that loop:
//   v16  (9B 16 heads x r 1024, 27B 24 heads x r 640, 4 groups, rope 64): 16-key tiles in a one-barrier software
//        pipeline (3 record tiles in flight; the score of tile k + 1, the softmax of tile k and the PV of tile k - 1 in
//        one step).
//   v9   (other ranks up to 1024, 8 / 16 / 24 heads): 32-key tiles, two record tiles in flight, three barriers per tile.
// Other shapes stay on the decode kernel.
//
// Before the read, a small kernel compacts each row's selection to the cells whose mask value is finite (masked cells
// contribute exp(-inf) = 0) and keeps their mask values, which are added to the logits; the query is scaled and
// rounded to f16 once per row.
//
// The q4_1 dequant (HFMA2) and P are f16, so the read is accurate to the f16 operand rounding (the 2e-3 max-relative
// bar of the reference engine's kernel gate); the softmax's expf is the -use_fast_math one, well inside that.

#include "mallard.cuh"

#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define MPF_AMPERE_DEVICE
#endif

// ------------------------------------------------------------------------------------------------ helpers

static __device__ __forceinline__ unsigned mpf_smem_addr(const void * p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// 16-byte async copy; src_bytes 0 zero-fills (nothing is read)
static __device__ __forceinline__ void mpf_cp_async16(void * dst, const void * src, const int src_bytes) {
#ifdef MPF_AMPERE_DEVICE
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(mpf_smem_addr(dst)), "l"(src), "r"(src_bytes));
#else
    GGML_UNUSED(dst); GGML_UNUSED(src); GGML_UNUSED(src_bytes);
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

static __device__ __forceinline__ void mpf_cp_async_commit() {
#ifdef MPF_AMPERE_DEVICE
    asm volatile("cp.async.commit_group;\n" ::);
#else
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

template <int N>
static __device__ __forceinline__ void mpf_cp_async_wait() {
#ifdef MPF_AMPERE_DEVICE
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#else
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

// D = A B + D, A 16x16 (row), B 16x8 (col), f16 operands, fp32 accumulate
static __device__ __forceinline__ void mpf_mma16816(float (&d)[4], const unsigned (&a)[4], const unsigned b0, const unsigned b1) {
#ifdef MPF_AMPERE_DEVICE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED(d); GGML_UNUSED(a); GGML_UNUSED(b0); GGML_UNUSED(b1);
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

static __device__ __forceinline__ unsigned mpf_movm_t(const unsigned x) {
#ifdef MPF_AMPERE_DEVICE
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
#else
    GGML_UNUSED(x);
    NO_DEVICE_CODE;
    return 0;
#endif // MPF_AMPERE_DEVICE
}

// fp32 -> IEEE binary16 bits (round to nearest even), kept in an integer register (stored with 16-bit or wider stores)
static __device__ __forceinline__ unsigned mpf_f16_bits(const float x) {
    return static_cast<unsigned>(__half_as_ushort(__float2half_rn(x)));
}

static __device__ __forceinline__ float mpf_f16_val(const unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

static __device__ __forceinline__ unsigned mpf_f16x2_bits(const float lo, const float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned *>(&h);
}

// exact f16 nibble values of two bytes (b0 bits 0-7, b1 bits 8-15): (lo or hi nibble of b0, of b1)
static __device__ __forceinline__ unsigned mpf_nib_pair(const unsigned two_bytes, const bool hi) {
    const unsigned t = (two_bytes & 0xffu) | ((two_bytes & 0xff00u) << 8);
    const unsigned v = ((hi ? (t >> 4) : t) & 0x000f000fu) | 0x64006400u;
    const __half2 k1024 = __half2half2(__ushort_as_half(static_cast<unsigned short>(0x6400u)));
    const __half2 r = __hsub2(*reinterpret_cast<const __half2 *>(&v), k1024);
    return *reinterpret_cast<const unsigned *>(&r);
}

// f16x2 of q4_1 elements: two bytes (b0 bits 0-7, b1 bits 8-15) -> (lo or hi nibble of b0, of b1) as HFMA2(q, d, m)
static __device__ __forceinline__ unsigned mpf_q4_pair(const unsigned two_bytes, const bool hi, const __half2 d2, const __half2 m2) {
    const unsigned t = (two_bytes & 0xffu) | ((two_bytes & 0xff00u) << 8);
    const unsigned n = (hi ? (t >> 4) : t) & 0x000f000fu;
    const unsigned v = n | 0x64006400u;
    const __half2 k1024 = __half2half2(__ushort_as_half(static_cast<unsigned short>(0x6400u)));
    const __half2 r = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&v), k1024), d2, m2);
    return *reinterpret_cast<const unsigned *>(&r);
}

// a key's staged record: its cache row [c | k_rope] (kv_chunks 16-B chunks) followed by its s scalars (s_chunks)
struct mpf_args {
    int n_rows;
    int G, rot;
    int kv_chunks, s_chunks;
    const uint16_t * q_lat;   // f16 [n_rows][H][r]   = scale q~
    const float    * q_rope;  // f32 [n_rows][H][rot] = scale q_rope
    const int      * idx;     // [n_rows][idx_ld] the row's selected cells with a finite mask value, ascending
    const float    * mv;      // [n_rows][idx_ld] their mask values
    int64_t          idx_ld;
    const int      * cnt;     // [n_rows] entries per row
    const uint8_t  * kv;      int64_t kv_nb1;
    const uint8_t  * s;       int64_t s_nb1;
    float          * out;     // f32 [H][n_rows][r]
};

static __device__ __forceinline__ const uint8_t * mpf_chunk_src(const mpf_args & a, const long long cell, const int c) {
    return c < a.kv_chunks ? a.kv + cell*a.kv_nb1 + c*16 : a.s + cell*a.s_nb1 + (c - a.kv_chunks)*16;
}

// staged record row stride: an odd number of 16-B units (the 4-B fragment loads of 16 keys spread over the banks)
static __host__ __device__ constexpr int mpf_stage_stride(const int recB) {
    return ((recB/16) & 1) ? recB : recB + 16;
}

static __host__ __device__ constexpr int mpf_round16(const long long x) {
    return (int) ((x + 15)/16*16);
}

// ------------------------------------------------------------------------------------------------ v16
// One CTA (8 warps) per query row, 16-key tiles. Step k of the pipeline: issue the gather of tile k + 3, PV(k - 1),
// softmax(k), score(k + 1), wait for tile k + 2, one block barrier; scores / P / alpha are double-buffered by tile
// parity. The cells (and mask values) of the next 256 keys are loaded into rings one block of tiles ahead.

static constexpr int MPF16_KT     = 16;
static constexpr int MPF16_RING   = 512;   // cell ring (entries)
static constexpr int MPF16_MVRING = 1024;  // mask-value ring: a block's values stay until its last softmax
static constexpr int MPF16_NST    = 3;     // record tiles in flight

template <int V>
struct mpf_ic {
    static constexpr int value = V;
};

template <int NT, int MT>
struct mpf16_geo {
    static constexpr int H = NT*8, R = MT*128, G = 4, ROT = 64, NRB = ROT/32, NST = MPF16_NST, KT = MPF16_KT;
    static constexpr int NBLK_C = R/32, RECB = 20*NBLK_C + 20*G*NRB + 4*G;
    static constexpr int SST = mpf_stage_stride(RECB);
    static constexpr int KPS = KT + 8;                // P row (halves)
    static constexpr int STAGE = 0;
    static constexpr int SL = STAGE + NST*KT*SST;
    static constexpr int MV = SL + MPF16_RING*8;
    static constexpr int PART = MV + MPF16_MVRING*4;
    static constexpr int PART_B = 8*NT*4*33*4;        // [warp][nt][c][33] fp32
    static constexpr int RP = PART + 2*PART_B;
    static constexpr int RP_B = NRB*H*KT*4;           // [b][head][key] fp32
    static constexpr int SG = RP + 2*RP_B;
    static constexpr int SG_B = KT*G*4;               // [key][group] fp32
    static constexpr int P16 = SG + 2*SG_B;
    static constexpr int P16_B = (H*KPS*2 + 15)/16*16;
    static constexpr int AL = P16 + 2*P16_B;
    static constexpr int LS = AL + 2*H*4;
    static constexpr int TOTAL = LS + H*4;
};

template <int NT, int MT>
static __global__ void __launch_bounds__(256, 1) k_mallard_prefill_attn_v16(const mpf_args a) {
#ifdef MPF_AMPERE_DEVICE
    using L = mpf16_geo<NT, MT>;
    constexpr int KT = L::KT, NW = 8, H = L::H, R = L::R, G = L::G, ROT = L::ROT, NRB = L::NRB, NST = L::NST;
    constexpr int HPG = H / G, NJ = (HPG + 3) / 4, NITEMS = G * NRB * NJ, NIT = (NITEMS + NW - 1) / NW;
    constexpr int NBLK_C = L::NBLK_C, SST = L::SST, RCH = L::RECB / 16, KPS = L::KPS;
    constexpr int HPT = 256 / KT, HP = (H + HPT - 1) / HPT;  // softmax: heads per pass, passes
    static_assert(NIT <= 2 && NITEMS % NW == 0 && NST >= 2, "v16 shape");
    extern __shared__ __align__(16) unsigned char smem[];
    long long * const sl  = reinterpret_cast<long long *>(smem + L::SL);
    float     * const smv = reinterpret_cast<float *>(smem + L::MV);
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int cnt = a.cnt[t];
    const int   * idx = a.idx + (long long) t * a.idx_ld;
    const float * mvr = a.mv  + (long long) t * a.idx_ld;
    const int kbase = warp * MT * 16;

    unsigned qb[MT][NT][2];
    const uint16_t * ql = a.q_lat + (long long) t * H * R;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint16_t * p = ql + (nt * 8 + gq) * R + kbase + mt * 16 + 2 * tq;
            qb[mt][nt][0] = *reinterpret_cast<const unsigned *>(p);
            qb[mt][nt][1] = *reinterpret_cast<const unsigned *>(p + 8);
        }
    }
    // rope items: B fragments of the two q planes (column gq = head quad j * 4 + gq / 2, plane gq & 1) and, for the
    // accumulator's head (j * 4 + tq), sum_j q_j of the 32-block
    unsigned rb[NIT][2][2];
    float rsq[NIT];
#pragma unroll
    for (int u = 0; u < NIT; ++u) {
        const int it = warp + NW * u;
        const int g = it / (NRB * NJ), b = (it / NJ) % NRB, j = it % NJ;
        const float * qr = a.q_rope + (long long) t * H * ROT;
        rsq[u] = 0.0f;
        rb[u][0][0] = rb[u][0][1] = rb[u][1][0] = rb[u][1][1] = 0u;
        const int hb = j * 4 + (gq >> 1);
        if (hb < HPG) {
            const float * q = qr + (g * HPG + hb) * ROT + b * 32;
            const bool lo = (gq & 1) != 0;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int r2 = 0; r2 < 2; ++r2) {
                    const int e = ks * 16 + r2 * 8 + 2 * tq;
                    float x0 = q[e], x1 = q[e + 1];
                    if (lo) {
                        x0 = __fsub_rn(x0, __half2float(__float2half_rn(x0)));
                        x1 = __fsub_rn(x1, __half2float(__float2half_rn(x1)));
                    }
                    rb[u][ks][r2] = mpf_f16x2_bits(x0, x1);
                }
            }
        }
        const int ha = j * 4 + tq;
        if (ha < HPG) {
            const float * q = qr + (g * HPG + ha) * ROT + b * 32;
            float sum = 0.0f;
            for (int e = 0; e < 32; ++e) {
                sum = __fadd_rn(sum, q[e]);
            }
            rsq[u] = sum;
        }
    }
    float O[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                O[mt][nt][c] = 0.0f;
            }
        }
    }
    unsigned cA[2][MT][4];
    float m_run[HP], l_run[HP];
#pragma unroll
    for (int hp = 0; hp < HP; ++hp) {
        m_run[hp] = -INFINITY;
        l_run[hp] = 0.0f;
    }

    long long pre_cell = 0;
    float     pre_mv   = 0.0f;
    // block (Lt / 16) + 1's cells: loaded when tile Lt (its predecessor block's first) is issued, stored one tile
    // later; the cell entries overwritten (block Lt / 16 - 1) were last read two blocks earlier, the mask values
    // (a ring of four blocks) four
    auto slot_ring = [&](const int Lt) {
        const int i = ((Lt >> 4) + 1) * 256 + tid;
        if ((Lt & 15) == 0) {
            pre_cell = i < cnt ? (long long) __ldg(idx + i) : 0;
            pre_mv   = i < cnt ? __ldg(mvr + i) : 0.0f;
        } else if ((Lt & 15) == 1) {
            sl[i & (MPF16_RING - 1)]    = pre_cell;
            smv[i & (MPF16_MVRING - 1)] = pre_mv;
        }
    };
    auto load_tile = [&](const int tile, const int slot) {
        uint8_t * buf = smem + L::STAGE + slot * (KT * SST);
#pragma unroll
        for (int k2 = 0; k2 < KT / NW; ++k2) {
            const int kk = warp + NW * k2, i = tile * KT + kk;
            const bool live = i < cnt;
            const long long cell = live ? sl[i & (MPF16_RING - 1)] : 0;
            for (int c = lane; c < RCH; c += 32) {
                mpf_cp_async16(buf + kk * SST + c * 16, live ? mpf_chunk_src(a, cell, c) : a.kv, live ? 16 : 0);
            }
        }
        mpf_cp_async_commit();
    };
    // score(tile) from its stage slot into the parity-Q buffers: scales, rope term, cA[Q], partials
    auto score = [&](auto QC, const int slot) {
        constexpr int Q = decltype(QC)::value;
        const uint8_t * stage = smem + L::STAGE + slot * (KT * SST);
        float * sgq = reinterpret_cast<float *>(smem + L::SG + Q * L::SG_B);
        float * rpq = reinterpret_cast<float *>(smem + L::RP + Q * L::RP_B);
        float * ptq = reinterpret_cast<float *>(smem + L::PART + Q * L::PART_B);
        if (tid < KT * G) {
            const int kk = tid / G, gg = tid - kk * G;
            sgq[tid] = *reinterpret_cast<const float *>(stage + kk * SST + (NBLK_C + G * NRB) * 20 + 4 * gg);
        }
        const uint8_t * r0 = stage + gq * SST;
        const uint8_t * r1 = r0 + 8 * SST;
#pragma unroll
        for (int u = 0; u < NIT; ++u) {
            const int it = warp + NW * u;
            const int g = it / (NRB * NJ), b = (it / NJ) % NRB, j = it % NJ;
            const int off = (NBLK_C + g * NRB + b) * 20;
            const unsigned dm0 = *reinterpret_cast<const unsigned *>(r0 + off);
            const unsigned dm1 = *reinterpret_cast<const unsigned *>(r1 + off);
            const unsigned p0 = *reinterpret_cast<const unsigned short *>(r0 + off + 4 + 2 * tq);
            const unsigned q0 = *reinterpret_cast<const unsigned short *>(r0 + off + 12 + 2 * tq);
            const unsigned p1 = *reinterpret_cast<const unsigned short *>(r1 + off + 4 + 2 * tq);
            const unsigned q1 = *reinterpret_cast<const unsigned short *>(r1 + off + 12 + 2 * tq);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const bool hi = ks == 1;  // elements 16 .. 31 = the high nibbles
                const unsigned af[4] = {mpf_nib_pair(p0, hi), mpf_nib_pair(p1, hi), mpf_nib_pair(q0, hi), mpf_nib_pair(q1, hi)};
                mpf_mma16816(acc, af, rb[u][ks][0], rb[u][ks][1]);
            }
            const int ha = j * 4 + tq;
            if (ha < HPG) {
                const int h = g * HPG + ha;
                const float d0 = mpf_f16_val(dm0 & 0xffffu), m0 = mpf_f16_val(dm0 >> 16);
                const float d1 = mpf_f16_val(dm1 & 0xffffu), m1 = mpf_f16_val(dm1 >> 16);
                rpq[(b * H + h) * KT + gq]     = __fmaf_rn(d0, __fadd_rn(acc[0], acc[1]), __fmul_rn(m0, rsq[u]));
                rpq[(b * H + h) * KT + gq + 8] = __fmaf_rn(d1, __fadd_rn(acc[2], acc[3]), __fmul_rn(m1, rsq[u]));
            }
        }
        float sc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sc[nt][c] = 0.0f;
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int c0 = kbase + mt * 16, bb = c0 >> 5;
            const bool hi = ((c0 >> 4) & 1) != 0;
            const unsigned dm0 = *reinterpret_cast<const unsigned *>(r0 + bb * 20);
            const unsigned dm1 = *reinterpret_cast<const unsigned *>(r1 + bb * 20);
            const unsigned p0 = *reinterpret_cast<const unsigned short *>(r0 + bb * 20 + 4 + 2 * tq);
            const unsigned q0 = *reinterpret_cast<const unsigned short *>(r0 + bb * 20 + 12 + 2 * tq);
            const unsigned p1 = *reinterpret_cast<const unsigned short *>(r1 + bb * 20 + 4 + 2 * tq);
            const unsigned q1 = *reinterpret_cast<const unsigned short *>(r1 + bb * 20 + 12 + 2 * tq);
            const __half2 d0 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm0 & 0xffffu)));
            const __half2 m0 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm0 >> 16)));
            const __half2 d1 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm1 & 0xffffu)));
            const __half2 m1 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm1 >> 16)));
            cA[Q][mt][0] = mpf_q4_pair(p0, hi, d0, m0);
            cA[Q][mt][1] = mpf_q4_pair(p1, hi, d1, m1);
            cA[Q][mt][2] = mpf_q4_pair(q0, hi, d0, m0);
            cA[Q][mt][3] = mpf_q4_pair(q1, hi, d1, m1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mpf_mma16816(sc[nt], cA[Q][mt], qb[mt][nt][0], qb[mt][nt][1]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                ptq[((warp * NT + nt) * 4 + c) * 33 + lane] = sc[nt][c];
            }
        }
    };
    // softmax(tile) from the parity-Q partials (key = tid % 16, head = pass * 16 + tid / 16) -> P (f16) and alpha
    auto softmax = [&](auto QC, const int tile) {
        constexpr int Q = decltype(QC)::value;
        const float * sgq = reinterpret_cast<const float *>(smem + L::SG + Q * L::SG_B);
        const float * rpq = reinterpret_cast<const float *>(smem + L::RP + Q * L::RP_B);
        const float * ptq = reinterpret_cast<const float *>(smem + L::PART + Q * L::PART_B);
        uint16_t * p16 = reinterpret_cast<uint16_t *>(smem + L::P16 + Q * L::P16_B);
        float * al = reinterpret_cast<float *>(smem + L::AL + Q * H * 4);
        const int nv = min(KT, cnt - tile * KT);
        const int key = tid & (KT - 1);
        const float mk = key < nv ? smv[(tile * KT + key) & (MPF16_MVRING - 1)] : 0.0f;
#pragma unroll
        for (int hp = 0; hp < HP; ++hp) {
            const int hr = hp * HPT + tid / KT;
            const bool hv = (H % HPT == 0) || hr < H;
            const int h = (H % HPT == 0) ? hr : min(hr, H - 1);
            const int nt = h >> 3, c = 2 * (key >> 3) + (h & 1), lw = (key & 7) * 4 + ((h & 7) >> 1);
            float rdv = 0.0f;
#pragma unroll
            for (int b = 0; b < NRB; ++b) {
                rdv = __fadd_rn(rdv, rpq[(b * H + h) * KT + key]);
            }
            float s = 0.0f;
#pragma unroll
            for (int w8 = 0; w8 < NW; ++w8) {
                s = __fadd_rn(s, ptq[((w8 * NT + nt) * 4 + c) * 33 + lw]);
            }
            const float l = key < nv ? __fadd_rn(__fadd_rn(__fmul_rn(sgq[key * G + h / HPG], s), rdv), mk) : -INFINITY;
            float mx = l;
#pragma unroll
            for (int o = KT / 2; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = m_run[hp];
            const float m_new = fmaxf(m_old, mx);
            const float p = l == -INFINITY ? 0.0f : expf(__fsub_rn(l, m_new));
            float ps = p;
#pragma unroll
            for (int o = KT / 2; o > 0; o >>= 1) {
                ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, o));
            }
            const float alpha = m_old == -INFINITY ? 0.0f : expf(__fsub_rn(m_old, m_new));
            l_run[hp] = __fadd_rn(__fmul_rn(l_run[hp], alpha), ps);
            m_run[hp] = m_new;
            if (hv) {
                p16[h * KPS + key] = static_cast<uint16_t>(mpf_f16_bits(p));
                if (key == 0) {
                    al[h] = alpha;
                }
            }
        }
    };
    // PV(tile) with cA[Q] and the parity-Q P / alpha
    auto pv = [&](auto QC) {
        constexpr int Q = decltype(QC)::value;
        const uint16_t * p16 = reinterpret_cast<const uint16_t *>(smem + L::P16 + Q * L::P16_B);
        const float * al = reinterpret_cast<const float *>(smem + L::AL + Q * H * 4);
        unsigned pb[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h0 = nt * 8 + 2 * tq;
            const float a0 = al[h0], a1 = al[h0 + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                O[mt][nt][0] *= a0;
                O[mt][nt][1] *= a1;
                O[mt][nt][2] *= a0;
                O[mt][nt][3] *= a1;
            }
            const uint16_t * pp = p16 + (nt * 8 + gq) * KPS + 2 * tq;
            pb[nt][0] = *reinterpret_cast<const unsigned *>(pp);
            pb[nt][1] = *reinterpret_cast<const unsigned *>(pp + 8);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            unsigned af[4];
            af[0] = mpf_movm_t(cA[Q][mt][0]);
            af[1] = mpf_movm_t(cA[Q][mt][2]);
            af[2] = mpf_movm_t(cA[Q][mt][1]);
            af[3] = mpf_movm_t(cA[Q][mt][3]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mpf_mma16816(O[mt][nt], af, pb[nt][0], pb[nt][1]);
            }
        }
    };

    using I0 = mpf_ic<0>;
    using I1 = mpf_ic<1>;
    const int ntiles = (cnt + KT - 1) / KT;
    int slot_ld = 0, slot_sc = 1 % NST;  // the slots of tile k (reloaded in step k) and of tile k + 1
    // step k: issue tile k + NST, [PV(k - 1)], softmax(k), [score(k + 1)], wait for tile k + 2, barrier
    auto block = [&](auto QC, auto PVC, auto SCC, const int k) {
        constexpr int Q = decltype(QC)::value;
        slot_ring(k + NST);
        load_tile(k + NST, slot_ld);
        if constexpr (decltype(PVC)::value) {
            pv(mpf_ic<1 - Q>{});
        }
        softmax(QC, k);
        if constexpr (decltype(SCC)::value) {
            score(mpf_ic<1 - Q>{}, slot_sc);
        }
        slot_ld = slot_ld + 1 == NST ? 0 : slot_ld + 1;
        slot_sc = slot_sc + 1 == NST ? 0 : slot_sc + 1;
        mpf_cp_async_wait<NST - 2>();
        __syncthreads();
    };
    using F = mpf_ic<0>;
    using T = mpf_ic<1>;
    if (ntiles > 0) {  // block-uniform
        for (int j = tid; j < MPF16_RING; j += 256) {  // blocks 0 and 1
            sl[j]  = j < cnt ? (long long) __ldg(idx + j) : 0;
            smv[j] = j < cnt ? __ldg(mvr + j) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < NST; ++s) {
            load_tile(s, s);
        }
        mpf_cp_async_wait<NST - 1>();
        __syncthreads();  // tile 0 in
        score(I0{}, 0);
        mpf_cp_async_wait<NST - 2>();
        __syncthreads();  // tile 1 in; part(0) published
        if (ntiles == 1) {
            block(I0{}, F{}, F{}, 0);
            pv(I0{});
        } else {
            block(I0{}, F{}, T{}, 0);
            int k = 1;
            for (; k + 2 < ntiles; k += 2) {
                block(I1{}, T{}, T{}, k);
                block(I0{}, T{}, T{}, k + 1);
            }
            if (k + 1 < ntiles) {
                block(I1{}, T{}, T{}, k);
                block(I0{}, T{}, F{}, k + 1);
                pv(I0{});
            } else {
                block(I1{}, T{}, F{}, k);
                pv(I1{});
            }
        }
    }
    mpf_cp_async_wait<0>();
    float * ls = reinterpret_cast<float *>(smem + L::LS);
#pragma unroll
    for (int hp = 0; hp < HP; ++hp) {
        const int h = hp * HPT + tid / KT;
        if (h < H && (tid & (KT - 1)) == 0) {
            ls[h] = l_run[hp];
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int h = nt * 8 + 2 * tq + (c & 1);
            const float lsum = ls[h];
            float * oh = a.out + ((long long) h * a.n_rows + t) * R;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int i = kbase + mt * 16 + gq + (c >> 1) * 8;
                oh[i] = lsum > 0.0f ? __fdiv_rn(O[mt][nt][c], lsum) : 0.0f;
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

// ------------------------------------------------------------------------------------------------ v9
// One CTA (8 warps) per query row, 32-key tiles (two 16-key m-tiles of the score), two record tiles in flight, three
// block barriers per tile; the cells of a window of W keys are resolved per refill. Ranks 512-1024 (MT = r / 128),
// any G / rope with at most 16 rope MMA items (2 per warp).

static constexpr int MPF9_KT = 32, MPF9_NW = 8, MPF9_MAX_ITEMS = 2;

struct mpf9_layout {
    int stage, stage1, sl, rp, sg, mk, part, p16, ms, ls, al, total;
};

static __host__ __device__ inline mpf9_layout mpf9_layout_of(const int recB, const int H, const int G, const int rot, const int nst, const int W) {
    constexpr int KT = MPF9_KT, NW = MPF9_NW;
    mpf9_layout L;
    int o = 0;
    const int sst = mpf_stage_stride(recB);
    L.stage  = o; o += mpf_round16((long long) KT * sst);
    L.stage1 = o; o += nst > 1 ? mpf_round16((long long) KT * sst) : 0;
    L.sl     = o; o += mpf_round16((long long) W * 8);
    L.rp     = o; o += mpf_round16((long long) (rot / 32) * KT * H * 4);
    L.sg     = o; o += mpf_round16((long long) KT * G * 4);
    L.mk     = o; o += mpf_round16((long long) KT * 4);
    L.part   = o; o += mpf_round16((long long) NW * KT * (H + 1) * 4);
    L.p16    = o; o += mpf_round16((long long) H * (KT + 8) * 2);
    L.ms     = o; o += mpf_round16((long long) H * 4);
    L.ls     = o; o += mpf_round16((long long) H * 4);
    L.al     = o; o += mpf_round16((long long) H * 4);
    L.total = o;
    return L;
}

template <int NT, int MT>
static __global__ void __launch_bounds__(MPF9_NW * 32, 1) k_mallard_prefill_attn_v9(const mpf_args a, const int nst, const int W) {
#ifdef MPF_AMPERE_DEVICE
    // warp w owns latent k-steps [w MT, (w + 1) MT) of R = NW MT 16; KT keys per tile = MK 16-key m-tiles of the
    // score (k-steps of the PV)
    constexpr int NW = MPF9_NW, KT = MPF9_KT;
    constexpr int H = NT * 8, R = MT * 16 * NW, PH = H + 1, NTH = NW * 32, MK = KT / 16, KPS = KT + 8;
    const int G = a.G, rot = a.rot, hpg = H / G, nrb = rot / 32, NJ = (hpg + 3) / 4;
    const int nitems = G * nrb * NJ;
    const int nblk_c = R / 32, nblk = nblk_c + G * rot / 32;
    const int recB = (a.kv_chunks + a.s_chunks) * 16;
    extern __shared__ __align__(16) unsigned char smem[];
    const mpf9_layout L = mpf9_layout_of(recB, H, G, rot, nst, W);
    uint8_t * const stage0 = smem + L.stage;
    uint8_t * const stage1 = smem + L.stage1;
    long long * sl  = reinterpret_cast<long long *>(smem + L.sl);
    float     * rp  = reinterpret_cast<float *>(smem + L.rp);
    float     * sg  = reinterpret_cast<float *>(smem + L.sg);
    float     * smk = reinterpret_cast<float *>(smem + L.mk);
    float     * part = reinterpret_cast<float *>(smem + L.part);
    uint16_t  * p16 = reinterpret_cast<uint16_t *>(smem + L.p16);
    float     * ms  = reinterpret_cast<float *>(smem + L.ms);
    float     * ls  = reinterpret_cast<float *>(smem + L.ls);
    float     * al  = reinterpret_cast<float *>(smem + L.al);

    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int cnt = a.cnt[t];
    const int   * idx = a.idx + (long long) t * a.idx_ld;
    const float * mvr = a.mv  + (long long) t * a.idx_ld;
    for (int h = tid; h < H; h += blockDim.x) {
        ms[h] = -INFINITY;
        ls[h] = 0.0f;
    }
    const int kbase = warp * MT * 16;
    unsigned qb[MT][NT][2];
    const uint16_t * ql = a.q_lat + (long long) t * H * R;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint16_t * p = ql + (nt * 8 + gq) * R + kbase + mt * 16 + 2 * tq;
            qb[mt][nt][0] = *reinterpret_cast<const unsigned *>(p);
            qb[mt][nt][1] = *reinterpret_cast<const unsigned *>(p + 8);
        }
    }
    unsigned rb[MPF9_MAX_ITEMS][2][2];
    float rsq[MPF9_MAX_ITEMS];
#pragma unroll
    for (int u = 0; u < MPF9_MAX_ITEMS; ++u) {
        const int it = warp + NW * u;
        rsq[u] = 0.0f;
        rb[u][0][0] = rb[u][0][1] = rb[u][1][0] = rb[u][1][1] = 0u;
        if (it < nitems) {
            const int g = it / (nrb * NJ), b = (it / NJ) % nrb, j = it % NJ;
            const float * qr = a.q_rope + (long long) t * H * rot;
            const int hb = j * 4 + (gq >> 1);
            if (hb < hpg) {
                const float * q = qr + (g * hpg + hb) * rot + b * 32;
                const bool lo = (gq & 1) != 0;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                    for (int r2 = 0; r2 < 2; ++r2) {
                        const int e = ks * 16 + r2 * 8 + 2 * tq;
                        float x0 = q[e], x1 = q[e + 1];
                        if (lo) {
                            x0 = __fsub_rn(x0, __half2float(__float2half_rn(x0)));
                            x1 = __fsub_rn(x1, __half2float(__float2half_rn(x1)));
                        }
                        rb[u][ks][r2] = mpf_f16x2_bits(x0, x1);
                    }
                }
            }
            const int ha = j * 4 + tq;
            if (ha < hpg) {
                const float * q = qr + (g * hpg + ha) * rot + b * 32;
                float sum = 0.0f;
                for (int e = 0; e < 32; ++e) {
                    sum = __fadd_rn(sum, q[e]);
                }
                rsq[u] = sum;
            }
        }
    }
    float O[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                O[mt][nt][c] = 0.0f;
            }
        }
    }

    const int rec_chunks = recB / 16, sst = mpf_stage_stride(recB);
    auto fill_slots = [&](const int key0) {
        for (int j = tid; j < W; j += NTH) {
            const int i = key0 + j;
            sl[j] = i < cnt ? (long long) __ldg(idx + i) : 0;
        }
    };
    auto load_stage = [&](const int tile, uint8_t * buf) {
#pragma unroll
        for (int k2 = 0; k2 < KT / NW; ++k2) {
            const int kk = warp + NW * k2, i = tile * KT + kk;
            const bool live = i < cnt;
            const long long cell = live ? sl[i & (W - 1)] : 0;
            for (int c = lane; c < rec_chunks; c += 32) {
                mpf_cp_async16(buf + kk * sst + c * 16, live ? mpf_chunk_src(a, cell, c) : a.kv, live ? 16 : 0);
            }
        }
        mpf_cp_async_commit();
    };

    const int ntiles = (cnt + KT - 1) / KT;
    // the mask values of the next tile, one tile ahead in a register (thread tid < KT: key tid of the tile)
    float mv_next = tid < KT && tid < cnt ? __ldg(mvr + tid) : 0.0f;
    if (ntiles > 0) {
        fill_slots(0);
        __syncthreads();
        load_stage(0, stage0);
        if (nst > 1 && ntiles > 1) {
            load_stage(1, stage1);
        }
    }
    constexpr int HPT = NTH / KT, HP = (H + HPT - 1) / HPT;  // heads per pass, passes
    for (int tile = 0; tile < ntiles; ++tile) {
        if (nst > 1 && tile + 1 < ntiles) {
            mpf_cp_async_wait<1>();
        } else {
            mpf_cp_async_wait<0>();
        }
        __syncthreads();  // records in; the previous tile's softmax / PV are done with rp, part, p16, al, smk
        uint8_t * const stage = (nst > 1 && (tile & 1)) ? stage1 : stage0;
        const int nxt = tile + nst;
        if (nxt < ntiles && ((nxt * KT) & (W - 1)) == 0) {
            fill_slots(nxt * KT);
        }
        const int nv = min(KT, cnt - tile * KT);
        if (tid < KT * G) {
            const int kk = tid / G, gg = tid - kk * G;
            sg[tid] = kk < nv ? *reinterpret_cast<const float *>(stage + kk * sst + nblk * 20 + 4 * gg) : 0.0f;
        }
        if (tid < KT) {
            smk[tid] = mv_next;
            const int i = (tile + 1) * KT + tid;
            mv_next = i < cnt ? __ldg(mvr + i) : 0.0f;
        }
        // rope items: 16 keys x 4 heads per m-tile, fp32 sum_j q_j n_j by MMA, then d_b (.) + m_b sum_j q_j
#pragma unroll
        for (int u = 0; u < MPF9_MAX_ITEMS; ++u) {
            const int it = warp + NW * u;
#pragma unroll
            for (int mk = 0; mk < MK; ++mk) {
                const uint8_t * r0 = stage + (mk * 16 + gq) * sst;
                const uint8_t * r1 = r0 + 8 * sst;
                if (it < nitems) {  // warp-uniform
                    const int g = it / (nrb * NJ), b = (it / NJ) % nrb, j = it % NJ;
                    const int off = (nblk_c + g * nrb + b) * 20;
                    const unsigned dm0 = *reinterpret_cast<const unsigned *>(r0 + off);
                    const unsigned dm1 = *reinterpret_cast<const unsigned *>(r1 + off);
                    const unsigned p0 = *reinterpret_cast<const unsigned short *>(r0 + off + 4 + 2 * tq);
                    const unsigned q0 = *reinterpret_cast<const unsigned short *>(r0 + off + 12 + 2 * tq);
                    const unsigned p1 = *reinterpret_cast<const unsigned short *>(r1 + off + 4 + 2 * tq);
                    const unsigned q1 = *reinterpret_cast<const unsigned short *>(r1 + off + 12 + 2 * tq);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const bool hi = ks == 1;
                        const unsigned af[4] = {mpf_nib_pair(p0, hi), mpf_nib_pair(p1, hi), mpf_nib_pair(q0, hi), mpf_nib_pair(q1, hi)};
                        mpf_mma16816(acc, af, rb[u][ks][0], rb[u][ks][1]);
                    }
                    const int ha = j * 4 + tq;
                    if (ha < hpg) {
                        const int h = g * hpg + ha;
                        const float d0 = mpf_f16_val(dm0 & 0xffffu), m0 = mpf_f16_val(dm0 >> 16);
                        const float d1 = mpf_f16_val(dm1 & 0xffffu), m1 = mpf_f16_val(dm1 >> 16);
                        rp[(b * KT + mk * 16 + gq) * H + h]     = __fmaf_rn(d0, __fadd_rn(acc[0], acc[1]), __fmul_rn(m0, rsq[u]));
                        rp[(b * KT + mk * 16 + gq + 8) * H + h] = __fmaf_rn(d1, __fadd_rn(acc[2], acc[3]), __fmul_rn(m1, rsq[u]));
                    }
                }
            }
        }
        // latent slice -> A fragments + score partials
        unsigned cA[MK][MT][4];
        float sc[MK][NT][4];
#pragma unroll
        for (int mk = 0; mk < MK; ++mk) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sc[mk][nt][c] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int mk = 0; mk < MK; ++mk) {
                const uint8_t * r0 = stage + (mk * 16 + gq) * sst;
                const uint8_t * r1 = r0 + 8 * sst;
                const int c0 = kbase + mt * 16, bb = c0 >> 5;
                const bool hi = ((c0 >> 4) & 1) != 0;
                const unsigned dm0 = *reinterpret_cast<const unsigned *>(r0 + bb * 20);
                const unsigned dm1 = *reinterpret_cast<const unsigned *>(r1 + bb * 20);
                const unsigned p0 = *reinterpret_cast<const unsigned short *>(r0 + bb * 20 + 4 + 2 * tq);
                const unsigned q0 = *reinterpret_cast<const unsigned short *>(r0 + bb * 20 + 12 + 2 * tq);
                const unsigned p1 = *reinterpret_cast<const unsigned short *>(r1 + bb * 20 + 4 + 2 * tq);
                const unsigned q1 = *reinterpret_cast<const unsigned short *>(r1 + bb * 20 + 12 + 2 * tq);
                const __half2 d0 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm0 & 0xffffu)));
                const __half2 m0 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm0 >> 16)));
                const __half2 d1 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm1 & 0xffffu)));
                const __half2 m1 = __half2half2(__ushort_as_half(static_cast<unsigned short>(dm1 >> 16)));
                cA[mk][mt][0] = mpf_q4_pair(p0, hi, d0, m0);
                cA[mk][mt][1] = mpf_q4_pair(p1, hi, d1, m1);
                cA[mk][mt][2] = mpf_q4_pair(q0, hi, d0, m0);
                cA[mk][mt][3] = mpf_q4_pair(q1, hi, d1, m1);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mpf_mma16816(sc[mk][nt], cA[mk][mt], qb[mt][nt][0], qb[mt][nt][1]);
                }
            }
        }
#pragma unroll
        for (int mk = 0; mk < MK; ++mk) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float * p0 = part + (warp * KT + mk * 16 + gq) * PH + nt * 8 + 2 * tq;
                float * p1 = p0 + 8 * PH;
                p0[0] = sc[mk][nt][0];
                p0[1] = sc[mk][nt][1];
                p1[0] = sc[mk][nt][2];
                p1[1] = sc[mk][nt][3];
            }
        }
        __syncthreads();  // rp, sg, smk, part complete; the stage is no longer read
        if (nxt < ntiles) {
            load_stage(nxt, stage);
        }

        // logits + online softmax
#pragma unroll
        for (int hp = 0; hp < HP; ++hp) {
            const int h = hp * HPT + tid / KT, key = tid & (KT - 1);
            const bool hv = h < H;
            float l = -INFINITY;
            if (hv && key < nv) {
                float rdv = 0.0f;
                for (int b = 0; b < nrb; ++b) {
                    rdv = __fadd_rn(rdv, rp[(b * KT + key) * H + h]);
                }
                float s = 0.0f;
#pragma unroll
                for (int w8 = 0; w8 < NW; ++w8) {
                    s = __fadd_rn(s, part[(w8 * KT + key) * PH + h]);
                }
                l = __fadd_rn(__fadd_rn(__fmul_rn(sg[key * G + h / hpg], s), rdv), smk[key]);
            }
            float mx = l;
#pragma unroll
            for (int o = KT / 2; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = hv ? ms[h] : -INFINITY;
            const float m_new = fmaxf(m_old, mx);
            const float p = l == -INFINITY ? 0.0f : expf(__fsub_rn(l, m_new));
            float ps = p;
#pragma unroll
            for (int o = KT / 2; o > 0; o >>= 1) {
                ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, o));
            }
            __syncwarp();
            if (hv) {
                p16[h * KPS + key] = static_cast<uint16_t>(mpf_f16_bits(p));
                if (key == 0) {
                    const float alpha = m_old == -INFINITY ? 0.0f : expf(__fsub_rn(m_old, m_new));
                    ls[h] = __fadd_rn(__fmul_rn(ls[h], alpha), ps);
                    ms[h] = m_new;
                    al[h] = alpha;
                }
            }
        }
        __syncthreads();  // P, alpha

        unsigned pb[MK][NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h0 = nt * 8 + 2 * tq;
            const float a0 = al[h0], a1 = al[h0 + 1];
            if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    O[mt][nt][0] *= a0;
                    O[mt][nt][1] *= a1;
                    O[mt][nt][2] *= a0;
                    O[mt][nt][3] *= a1;
                }
            }
#pragma unroll
            for (int mk = 0; mk < MK; ++mk) {
                const uint16_t * pp = p16 + (nt * 8 + gq) * KPS + mk * 16 + 2 * tq;
                pb[mk][nt][0] = *reinterpret_cast<const unsigned *>(pp);
                pb[mk][nt][1] = *reinterpret_cast<const unsigned *>(pp + 8);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int mk = 0; mk < MK; ++mk) {
                unsigned af[4];
                af[0] = mpf_movm_t(cA[mk][mt][0]);
                af[1] = mpf_movm_t(cA[mk][mt][2]);
                af[2] = mpf_movm_t(cA[mk][mt][1]);
                af[3] = mpf_movm_t(cA[mk][mt][3]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mpf_mma16816(O[mt][nt], af, pb[mk][nt][0], pb[mk][nt][1]);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int h = nt * 8 + 2 * tq + (c & 1);
            const float lsum = ls[h];
            float * oh = a.out + ((long long) h * a.n_rows + t) * R;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int i = kbase + mt * 16 + gq + (c >> 1) * 8;
                oh[i] = lsum > 0.0f ? __fdiv_rn(O[mt][nt][c], lsum) : 0.0f;
            }
        }
    }
#else
    GGML_UNUSED(a); GGML_UNUSED(nst); GGML_UNUSED(W);
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

// ------------------------------------------------------------------------------------------------ prep kernels

// grid (n_rows, H): q~ -> f16(scale q~) [t][h][r], q_rope -> scale q_rope [t][h][rot]
static __global__ void k_mallard_prefill_q_prep(
        const char * __restrict__ q_lat, const int64_t ql_nb1, const int64_t ql_nb2,
        const char * __restrict__ q_rope, const int64_t qr_nb1, const int64_t qr_nb2,
        const int r, const int rot, const int H, const int n_rows, const float scale,
        uint16_t * __restrict__ ql16, float * __restrict__ qr32) {
    const int t = blockIdx.x, h = blockIdx.y;
    const float * ql = reinterpret_cast<const float *>(q_lat  + t*ql_nb1 + h*ql_nb2);
    const float * qr = reinterpret_cast<const float *>(q_rope + t*qr_nb1 + h*qr_nb2);
    uint16_t * o16 = ql16 + ((int64_t) t*H + h)*r;
    float    * o32 = qr32 + ((int64_t) t*H + h)*rot;
    for (int i = threadIdx.x; i < r; i += blockDim.x) {
        o16[i] = (uint16_t) mpf_f16_bits(__fmul_rn(ql[i], scale));
    }
    for (int i = threadIdx.x; i < rot; i += blockDim.x) {
        o32[i] = __fmul_rn(qr[i], scale);
    }
    GGML_UNUSED(n_rows);
}

static constexpr int MPF_COMPACT_THREADS = 1024;

// grid n_rows: the row's selected cells with a finite mask value (in selection order) and those values
static __global__ void __launch_bounds__(MPF_COMPACT_THREADS) k_mallard_prefill_compact(
        const int32_t * __restrict__ idx, const int64_t idx_ld, const int k,
        const char * __restrict__ mask, const int64_t m_nb1, const int mask_f16,
        int * __restrict__ idx_c, float * __restrict__ mv_c, int * __restrict__ cnt) {
    __shared__ int s_warp[MPF_COMPACT_THREADS/32];
    __shared__ int s_base;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t * ir = idx + t*idx_ld;
    const char    * mr = mask + t*m_nb1;
    int   * oi = idx_c + t*(int64_t) k;
    float * om = mv_c  + t*(int64_t) k;
    if (tid == 0) {
        s_base = 0;
    }
    for (int j0 = 0; j0 < k; j0 += MPF_COMPACT_THREADS) {
        const int j = j0 + tid;
        int   cell = 0;
        float mv   = -INFINITY;
        if (j < k) {
            cell = ir[j];
            mv = mask_f16 ? __half2float(reinterpret_cast<const half *>(mr)[cell]) : reinterpret_cast<const float *>(mr)[cell];
        }
        const bool keep = mv != -INFINITY && !(mv != mv);
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
        __syncthreads();  // s_base of the previous chunk is final; s_warp is free
        if (lane == 0) {
            s_warp[warp] = __popc(bal);
        }
        __syncthreads();
        if (warp == 0) {
            const int v = lane < MPF_COMPACT_THREADS/32 ? s_warp[lane] : 0;
            int x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) {
                    x += y;
                }
            }
            if (lane < MPF_COMPACT_THREADS/32) {
                s_warp[lane] = x - v;  // exclusive
            }
        }
        __syncthreads();
        const int base = s_base + s_warp[warp];
        if (keep) {
            const int pos = base + __popc(bal & ((1u << lane) - 1u));
            oi[pos] = cell;
            om[pos] = mv;
        }
        __syncthreads();
        if (tid == MPF_COMPACT_THREADS - 1) {
            s_base = base + __popc(bal);
        }
    }
    __syncthreads();
    if (tid == 0) {
        cnt[t] = s_base;
    }
}

// ------------------------------------------------------------------------------------------------ indexer scores
// GGML_OP_MALLARD_INDEXER_TOPK's scores for prompt-sized ubatches on tensor cores (the top-k select is the decode
// op's): M = 64 (row, head) pairs (64 / H rows), N = 64-key tiles, K = d. The q8_0 codes enter the MMA as exact f16
// values; each 32-lane block's partial dot gets a fresh fp32 accumulator and is scaled by its d in fp32. The query
// rows enter as f16 planes of q 2^e (e per row puts the row max in [2^13, 2^14)): the high plane is exact for a
// bf16-valued query (the graph's q_I), and a second plane (the residual) is added for the rows of a CTA where it is
// not, so every product is exact and only the summation order differs from the SIMT kernel's fp32 chains.

static constexpr int MIX_TC_KT  = 64;    // keys per tile
static constexpr int MIX_TC_NW  = 8;     // warps per CTA, 16 (row, head) pairs each
static constexpr int MIX_TC_OUT = MIX_TC_KT + 4;

static __device__ __forceinline__ void mpf_ldsm_x4(unsigned (&r)[4], const void * p) {
#ifdef MPF_AMPERE_DEVICE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(mpf_smem_addr(p)));
#else
    GGML_UNUSED(r); GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

// grid n_rows, 128 threads: q [d, H, n_rows] (row stride q_nb2, head stride q_nb1) -> planes [2][n_rows][H d] (f16
// bits of x 2^e and of the residual), scale 2^-e, and whether the row needs the second plane
static __global__ void __launch_bounds__(128) k_mallard_ix_q_prep(
        const char * __restrict__ q, const int64_t q_nb1, const int64_t q_nb2, const int D, const int H, const int n_rows,
        uint16_t * __restrict__ planes, float * __restrict__ q_scale, int * __restrict__ q_two) {
    __shared__ float red[4];
    __shared__ int   two;
    const int r = blockIdx.x, tid = threadIdx.x, W = H*D;
    float mx = 0.0f;
    for (int e = tid; e < W; e += blockDim.x) {
        const int h = e / D, i = e - h*D;
        mx = fmaxf(mx, fabsf(reinterpret_cast<const float *>(q + r*q_nb2 + h*q_nb1)[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    if ((tid & 31) == 0) {
        red[tid >> 5] = mx;
    }
    if (tid == 0) {
        two = 0;
    }
    __syncthreads();
    const float amax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    int ex = 0;
    const unsigned be = (__float_as_uint(amax) >> 23) & 0xffu;
    if (amax > 0.0f && be != 0xffu) {
        ex = be == 0 ? 100 : min(max(14 - ((int) be - 126), -100), 100);  // amax in [2^(be - 127), 2^(be - 126))
    }
    const float sc = __uint_as_float((unsigned) (127 + ex) << 23);  // 2^ex, exact
    if (tid == 0) {
        q_scale[r] = __uint_as_float((unsigned) (127 - ex) << 23);
    }
    const int64_t plane = (int64_t) n_rows*W;
    int need = 0;
    for (int e = tid; e < W; e += blockDim.x) {
        const int h = e / D, i = e - h*D;
        const float x = __fmul_rn(reinterpret_cast<const float *>(q + r*q_nb2 + h*q_nb1)[i], sc);
        const unsigned hi = mpf_f16_bits(x);
        const float r1 = __fsub_rn(x, mpf_f16_val(hi));
        need |= r1 != 0.0f;
        planes[(int64_t) r*W + e]         = (uint16_t) hi;
        planes[plane + (int64_t) r*W + e] = (uint16_t) mpf_f16_bits(r1);
    }
    if (need) {
        two = 1;
    }
    __syncthreads();
    if (tid == 0) {
        q_two[r] = two;
    }
}

// grid (ceil(n_kv / kb), ceil(n_rows / (MIX_TC_NW*16 / HI))), MIX_TC_NW warps; q8_0 key rows are contiguous (k_nb2 = RB)
template <int HI, int KD>
static __global__ void __launch_bounds__(MIX_TC_NW*32) k_mallard_ix_score_tc(
        const uint8_t * __restrict__ k, const int n_kv, const int kb,
        const uint16_t * __restrict__ planes, const float * __restrict__ q_scale, const int * __restrict__ q_two, const int n_rows,
        const char * __restrict__ mask, const int64_t m_nb1, const int mask_f16, float * __restrict__ scores) {
#ifdef MPF_AMPERE_DEVICE
    constexpr int D = KD*16, RW = 16/HI, RT = MIX_TC_NW*RW, CS = D + 8, NB = D/32, RB = NB*34, W = HI*D;
    constexpr int STAGE_B = (MIX_TC_KT*RB + 15)/16*16;
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t  * stage = smem;
    uint16_t * codes = reinterpret_cast<uint16_t *>(smem + STAGE_B);
    float    * dsc   = reinterpret_cast<float *>(codes + MIX_TC_KT*CS);
    float    * sout  = dsc + MIX_TC_KT*NB;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, tq = lane & 3;
    const int row0 = blockIdx.y*RT;
    const int kb0 = blockIdx.x*kb, kb1 = min(kb0 + kb, n_kv);
    const int two = __syncthreads_or(tid < RT && row0 + tid < n_rows && q_two[row0 + tid] != 0);

    // A fragments (query planes) and the rows' scales, in registers for the whole CTA
    unsigned aF[2][KD][4];
    float qs[2];
    const int64_t plane = (int64_t) n_rows*W;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int m = gq + hh*8, row = row0 + warp*RW + m/HI, j = m % HI;
        const bool ok = row < n_rows;
        qs[hh] = ok ? q_scale[row] : 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int ks = 0; ks < KD; ++ks) {
                const uint16_t * qp = planes + p*plane + (int64_t) (ok ? row : 0)*W + j*D + ks*16 + 2*tq;
                aF[p][ks][hh]     = ok && (p == 0 || two) ? *reinterpret_cast<const unsigned *>(qp)     : 0u;
                aF[p][ks][hh + 2] = ok && (p == 0 || two) ? *reinterpret_cast<const unsigned *>(qp + 8) : 0u;
            }
        }
    }

    constexpr int NCH = MIX_TC_KT*RB/16;  // 16-B chunks of a full tile
    auto load_tile = [&](const int k0) {
        const int64_t valid = (int64_t) (min(k0 + MIX_TC_KT, n_kv) - k0)*RB;
        const uint8_t * src0 = k + (int64_t) k0*RB;
        for (int c = tid; c < NCH; c += blockDim.x) {
            const int64_t rem = valid - (int64_t) c*16;
            const int nb = rem <= 0 ? 0 : (rem >= 16 ? 16 : (int) rem);
            mpf_cp_async16(stage + c*16, nb > 0 ? src0 + c*16 : k, nb);
        }
        mpf_cp_async_commit();
    };

    load_tile(kb0);
    for (int k0 = kb0; k0 < kb1; k0 += MIX_TC_KT) {
        mpf_cp_async_wait<0>();
        __syncthreads();
        // int8 codes -> exact f16 values, block scales -> fp32
        for (int i = tid; i < MIX_TC_KT*(D/2); i += blockDim.x) {
            const int kk = i / (D/2), e2 = 2*(i - kk*(D/2)), b = e2 >> 5;
            const uint8_t * cp = stage + kk*RB + b*34 + 2 + (e2 & 31);
            const __half2 h = __halves2half2(__int2half_rn((int) (int8_t) cp[0]), __int2half_rn((int) (int8_t) cp[1]));
            *reinterpret_cast<__half2 *>(codes + kk*CS + e2) = h;
        }
        for (int i = tid; i < MIX_TC_KT*NB; i += blockDim.x) {
            const int kk = i / NB, b = i - kk*NB;
            dsc[i] = __half2float(*reinterpret_cast<const half *>(stage + kk*RB + b*34));
        }
        __syncthreads();
        if (k0 + MIX_TC_KT < kb1) {
            load_tile(k0 + MIX_TC_KT);
        }

        float tot[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tot[ni][c] = 0.0f;
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float acc[8][4];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[ni][c] = 0.0f;
                }
            }
#pragma unroll
            for (int ks = 2*b; ks < 2*b + 2; ++ks) {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    unsigned bf[4];
                    mpf_ldsm_x4(bf, codes + (nj*16 + (lane & 7) + (lane >> 4)*8)*CS + ks*16 + ((lane >> 3) & 1)*8);
                    if (two) {
                        mpf_mma16816(acc[2*nj],     aF[1][ks], bf[0], bf[1]);
                        mpf_mma16816(acc[2*nj + 1], aF[1][ks], bf[2], bf[3]);
                    }
                    mpf_mma16816(acc[2*nj],     aF[0][ks], bf[0], bf[1]);
                    mpf_mma16816(acc[2*nj + 1], aF[0][ks], bf[2], bf[3]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = ni*8 + 2*tq + (c & 1);
                    tot[ni][c] = __fmaf_rn(acc[ni][c], dsc[col*NB + b], tot[ni][c]);
                }
            }
        }
        // epilogue: dot = tot 2^-e, ReLU, heads summed in head order
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = gq + hh*8, lr = m/HI, j = m % HI;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = ni*8 + 2*tq + e;
                    const float dot  = __fmul_rn(tot[ni][hh*2 + e], qs[hh]);
                    const float term = dot > 0.0f ? dot : 0.0f;
                    float I = 0.0f;
#pragma unroll
                    for (int jj = 0; jj < HI; ++jj) {
                        const int src = ((lr*HI + jj - hh*8) << 2) | tq;
                        I = __fadd_rn(I, HI == 1 ? term : __shfl_sync(0xffffffffu, term, src));
                    }
                    if (j == 0) {
                        sout[(warp*RW + lr)*MIX_TC_OUT + col] = I;
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < RT*MIX_TC_KT; i += blockDim.x) {
            const int lr = i / MIX_TC_KT, c = i - lr*MIX_TC_KT;
            const int row = row0 + lr, s = k0 + c;
            if (row < n_rows && s < n_kv) {
                const char * mr = mask + row*m_nb1;
                const float mv = mask_f16 ? __half2float(reinterpret_cast<const half *>(mr)[s]) : reinterpret_cast<const float *>(mr)[s];
                scores[(int64_t) row*n_kv + s] = __fadd_rn(sout[lr*MIX_TC_OUT + c], mv);
            }
        }
    }
#else
    GGML_UNUSED(k); GGML_UNUSED(n_kv); GGML_UNUSED(kb); GGML_UNUSED(planes); GGML_UNUSED(q_scale); GGML_UNUSED(q_two); GGML_UNUSED(n_rows);
    GGML_UNUSED(mask); GGML_UNUSED(m_nb1); GGML_UNUSED(mask_f16); GGML_UNUSED(scores);
    NO_DEVICE_CODE;
#endif // MPF_AMPERE_DEVICE
}

// ------------------------------------------------------------------------------------------------ host

static int mallard_prefill_attn_mode() {
    // GGML_CUDA_MALLARD_ATTN_PREFILL: 0 = the decode kernel for every ubatch, 9 = v9 also where v16 serves,
    // 1 (default) = v16 where it serves, else v9
    static const int mode = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_ATTN_PREFILL");
        return v && *v ? atoi(v) : 1;
    }();
    return mode;
}

static bool mpf16_serves(const int H, const int r, const int G, const int rot) {
    return G == 4 && rot == 64 && ((H == 16 && r == 1024) || (H == 24 && r == 640));
}

static bool mpf9_serves(const int H, const int r, const int G, const int rot) {
    if (H != 8 && H != 16 && H != 24) {
        return false;
    }
    if (r != 512 && r != 640 && r != 768 && r != 1024) {
        return false;
    }
    if (G <= 0 || H % G != 0 || rot <= 0 || rot % 32 != 0) {
        return false;
    }
    const int hpg = H / G;
    return G * (rot / 32) * ((hpg + 3) / 4) <= MPF9_NW * MPF9_MAX_ITEMS;
}

// the largest W (cell window, a power of two >= 2 KT) and nst (1 or 2) that fit the device's shared memory
static bool mpf9_config(const int recB, const int H, const int G, const int rot, const size_t smpbo, int & nst, int & W, size_t & smem) {
    for (int cfg = 0; cfg < 10; ++cfg) {
        const int n = cfg < 5 ? 2 : 1, w = 1024 >> (cfg % 5);
        const mpf9_layout L = mpf9_layout_of(recB, H, G, rot, n, w);
        if ((size_t) L.total <= smpbo) {
            nst = n; W = w; smem = L.total;
            return true;
        }
    }
    return false;
}

static void mpf_smem_attr(const void * kernel, size_t (&set)[GGML_CUDA_MAX_DEVICES], const size_t smem) {
    const int dev = ggml_cuda_get_device();
    if (smem > 48*1024 && smem > set[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        set[dev] = smem;
    }
}

template <int NT, int MT>
static void mpf16_launch(const mpf_args & a, cudaStream_t stream) {
    static size_t attr_set[GGML_CUDA_MAX_DEVICES] = {};
    using L = mpf16_geo<NT, MT>;
    mpf_smem_attr((const void *) k_mallard_prefill_attn_v16<NT, MT>, attr_set, L::TOTAL);
    k_mallard_prefill_attn_v16<NT, MT><<<a.n_rows, 256, L::TOTAL, stream>>>(a);
}

template <int NT, int MT>
static void mpf9_launch(const mpf_args & a, const int nst, const int W, const size_t smem, cudaStream_t stream) {
    static size_t attr_set[GGML_CUDA_MAX_DEVICES] = {};
    mpf_smem_attr((const void *) k_mallard_prefill_attn_v9<NT, MT>, attr_set, smem);
    k_mallard_prefill_attn_v9<NT, MT><<<a.n_rows, MPF9_NW*32, smem, stream>>>(a, nst, W);
}

template <int NT>
static void mpf9_launch_mt(const mpf_args & a, const int r, const int nst, const int W, const size_t smem, cudaStream_t stream) {
    switch (r) {
        case  512: mpf9_launch<NT, 4>(a, nst, W, smem, stream); break;
        case  640: mpf9_launch<NT, 5>(a, nst, W, smem, stream); break;
        case  768: mpf9_launch<NT, 6>(a, nst, W, smem, stream); break;
        case 1024: mpf9_launch<NT, 8>(a, nst, W, smem, stream); break;
        default: GGML_ABORT("mallard prefill read: unsupported rank %d", r);
    }
}

// which prefill kernel serves this read (0 = none: the caller runs the decode kernel)
static int mpf_kernel_for(const int device, const ggml_tensor * dst, int & nst, int & W, size_t & smem) {
    const ggml_tensor * q_lat = dst->src[0];
    const ggml_tensor * kv    = dst->src[2];
    const ggml_tensor * s     = dst->src[3];
    const int r   = (int) q_lat->ne[0];
    const int H   = (int) q_lat->ne[2];
    const int rot = (int) dst->src[1]->ne[0];
    const int G   = (int) s->ne[0];
    const int cc  = ggml_cuda_info().devices[device].cc;
    if (!ampere_mma_available(cc) || !cp_async_available(cc) || kv->type != GGML_TYPE_Q4_1) {
        return 0;
    }
    // a cache row is a whole number of 16-B chunks, the s scalars of a cell too, both 16-B aligned
    const int64_t rec = (int64_t) (r + G*rot)/32*20;
    if ((r + G*rot) % 32 != 0 || rec % 16 != 0 || (G*4) % 16 != 0) {
        return 0;
    }
    if (kv->nb[1] % 16 != 0 || s->nb[1] % 16 != 0 || ((uintptr_t) kv->data) % 16 != 0 || ((uintptr_t) s->data) % 16 != 0) {
        return 0;
    }
    const int mode = mallard_prefill_attn_mode();
    if (mode == 0) {
        return 0;
    }
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;
    if (mode != 9 && mpf16_serves(H, r, G, rot)) {
        const size_t need = H == 16 ? mpf16_geo<2, 8>::TOTAL : mpf16_geo<3, 5>::TOTAL;
        if (need <= smpbo) {
            smem = need;
            return 16;
        }
    }
    if (mpf9_serves(H, r, G, rot) && mpf9_config((int) rec + G*4, H, G, rot, smpbo, nst, W, smem)) {
        return 9;
    }
    return 0;
}

bool ggml_cuda_mallard_sparse_attn_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q_lat  = dst->src[0];
    const ggml_tensor * q_rope = dst->src[1];
    const ggml_tensor * kv     = dst->src[2];
    const ggml_tensor * s      = dst->src[3];
    const ggml_tensor * idx    = dst->src[4];
    const ggml_tensor * mask   = dst->src[5];

    int nst = 0, W = 0;
    size_t smem = 0;
    const int ver = mpf_kernel_for(ctx.device, dst, nst, W, smem);
    if (ver == 0) {
        return false;
    }
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int r      = (int) q_lat->ne[0];
    const int n_rows = (int) q_lat->ne[1];
    const int H      = (int) q_lat->ne[2];
    const int rot    = (int) q_rope->ne[0];
    const int G      = (int) s->ne[0];
    const int k      = (int) idx->ne[0];
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<uint16_t> ql16 (pool, (size_t) n_rows*H*r);
    ggml_cuda_pool_alloc<float>    qr32 (pool, (size_t) n_rows*H*rot);
    ggml_cuda_pool_alloc<int>      idx_c(pool, (size_t) n_rows*k);
    ggml_cuda_pool_alloc<float>    mv_c (pool, (size_t) n_rows*k);
    ggml_cuda_pool_alloc<int>      cnt  (pool, (size_t) n_rows);

    k_mallard_prefill_q_prep<<<dim3(n_rows, H), 256, 0, stream>>>(
            (const char *) q_lat->data, q_lat->nb[1], q_lat->nb[2], (const char *) q_rope->data, q_rope->nb[1], q_rope->nb[2],
            r, rot, H, n_rows, scale, ql16.get(), qr32.get());
    CUDA_CHECK(cudaGetLastError());
    k_mallard_prefill_compact<<<n_rows, MPF_COMPACT_THREADS, 0, stream>>>(
            (const int32_t *) idx->data, idx->nb[1] / (int64_t) sizeof(int32_t), k,
            (const char *) mask->data, mask->nb[1], mask->type == GGML_TYPE_F16, idx_c.get(), mv_c.get(), cnt.get());
    CUDA_CHECK(cudaGetLastError());

    mpf_args a;
    a.n_rows    = n_rows;
    a.G         = G;
    a.rot       = rot;
    a.kv_chunks = (r + G*rot)/32*20/16;
    a.s_chunks  = G*4/16;
    a.q_lat     = ql16.get();
    a.q_rope    = qr32.get();
    a.idx       = idx_c.get();
    a.mv        = mv_c.get();
    a.idx_ld    = k;
    a.cnt       = cnt.get();
    a.kv        = (const uint8_t *) kv->data; a.kv_nb1 = kv->nb[1];
    a.s         = (const uint8_t *) s->data;  a.s_nb1  = s->nb[1];
    a.out       = (float *) dst->data;

    if (ver == 16) {
        if (H == 16) {
            mpf16_launch<2, 8>(a, stream);
        } else {
            mpf16_launch<3, 5>(a, stream);
        }
    } else {
        switch (H) {
            case  8: mpf9_launch_mt<1>(a, r, nst, W, smem, stream); break;
            case 16: mpf9_launch_mt<2>(a, r, nst, W, smem, stream); break;
            case 24: mpf9_launch_mt<3>(a, r, nst, W, smem, stream); break;
            default: GGML_ABORT("mallard prefill read: unsupported head count %d", H);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------ indexer host

static bool mallard_ix_tc_enabled() {
    // GGML_CUDA_MALLARD_IX_TC=0: the SIMT score kernel (the decode op's exact fp32 chains) for every ubatch
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_MALLARD_IX_TC");
        return !(v && *v && atoi(v) == 0);
    }();
    return on;
}

static size_t mix_tc_smem(const int D, const int HI) {
    const int NB = D/32, RB = NB*34;
    return (size_t) (MIX_TC_KT*RB + 15)/16*16 + (size_t) MIX_TC_KT*(D + 8)*2 + (size_t) MIX_TC_KT*NB*4 +
           (size_t) (MIX_TC_NW*16/HI)*MIX_TC_OUT*4;
}

bool ggml_cuda_mallard_ix_score_prefill_supported(int device, const ggml_tensor * q, const ggml_tensor * k) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!mallard_ix_tc_enabled() || !ampere_mma_available(cc) || !cp_async_available(cc)) {
        return false;
    }
    const int64_t D = q->ne[0], HI = q->ne[1];
    if (k->type != GGML_TYPE_Q8_0 || (D != 64 && D != 128) || (HI != 1 && HI != 2 && HI != 4 && HI != 8)) {
        return false;
    }
    if (k->nb[2] != (size_t) (D/32*34) || ((uintptr_t) k->data) % 16 != 0) {
        return false;
    }
    return mix_tc_smem((int) D, (int) HI) <= ggml_cuda_info().devices[device].smpbo;
}

template <int HI, int KD>
static void mix_tc_launch(const dim3 grid, const size_t smem, cudaStream_t stream, const uint8_t * k, const int n_kv, const int kb,
        const uint16_t * planes, const float * q_scale, const int * q_two, const int n_rows,
        const char * mask, const int64_t m_nb1, const int mask_f16, float * scores) {
    static size_t attr_set[GGML_CUDA_MAX_DEVICES] = {};
    mpf_smem_attr((const void *) k_mallard_ix_score_tc<HI, KD>, attr_set, smem);
    k_mallard_ix_score_tc<HI, KD><<<grid, MIX_TC_NW*32, smem, stream>>>(k, n_kv, kb, planes, q_scale, q_two, n_rows, mask, m_nb1, mask_f16, scores);
}

template <int HI>
static void mix_tc_launch_d(const int D, const dim3 grid, const size_t smem, cudaStream_t stream, const uint8_t * k, const int n_kv, const int kb,
        const uint16_t * planes, const float * q_scale, const int * q_two, const int n_rows,
        const char * mask, const int64_t m_nb1, const int mask_f16, float * scores) {
    if (D == 64) {
        mix_tc_launch<HI, 4>(grid, smem, stream, k, n_kv, kb, planes, q_scale, q_two, n_rows, mask, m_nb1, mask_f16, scores);
    } else {
        mix_tc_launch<HI, 8>(grid, smem, stream, k, n_kv, kb, planes, q_scale, q_two, n_rows, mask, m_nb1, mask_f16, scores);
    }
}

void ggml_cuda_mallard_ix_score_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * q, const ggml_tensor * k,
        const ggml_tensor * mask, float * scores) {
    const int D = (int) q->ne[0], HI = (int) q->ne[1], n_rows = (int) q->ne[2], n_kv = (int) k->ne[2];
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<uint16_t> planes (pool, (size_t) 2*n_rows*HI*D);
    ggml_cuda_pool_alloc<float>    q_scale(pool, (size_t) n_rows);
    ggml_cuda_pool_alloc<int>      q_two  (pool, (size_t) n_rows);

    k_mallard_ix_q_prep<<<n_rows, 128, 0, stream>>>((const char *) q->data, q->nb[1], q->nb[2], D, HI, n_rows,
            planes.get(), q_scale.get(), q_two.get());
    CUDA_CHECK(cudaGetLastError());

    // keys per CTA: whole 64-key tiles, as many as still give every SM two CTAs (each CTA re-reads its keys once)
    const int rt = MIX_TC_NW*16/HI, ry = (n_rows + rt - 1)/rt, nsm = ggml_cuda_info().devices[ctx.device].nsm;
    int kb = 4096;
    while (kb > MIX_TC_KT && (int64_t) ((n_kv + kb - 1)/kb)*ry < 2*nsm) {
        kb /= 2;
    }
    const dim3   grid((n_kv + kb - 1)/kb, ry);
    const size_t smem = mix_tc_smem(D, HI);
    const uint8_t * kd = (const uint8_t *) k->data;
    const char * md = (const char *) mask->data;
    const int m_f16 = mask->type == GGML_TYPE_F16;
    switch (HI) {
        case 1: mix_tc_launch_d<1>(D, grid, smem, stream, kd, n_kv, kb, planes.get(), q_scale.get(), q_two.get(), n_rows, md, mask->nb[1], m_f16, scores); break;
        case 2: mix_tc_launch_d<2>(D, grid, smem, stream, kd, n_kv, kb, planes.get(), q_scale.get(), q_two.get(), n_rows, md, mask->nb[1], m_f16, scores); break;
        case 4: mix_tc_launch_d<4>(D, grid, smem, stream, kd, n_kv, kb, planes.get(), q_scale.get(), q_two.get(), n_rows, md, mask->nb[1], m_f16, scores); break;
        case 8: mix_tc_launch_d<8>(D, grid, smem, stream, kd, n_kv, kb, planes.get(), q_scale.get(), q_two.get(), n_rows, md, mask->nb[1], m_f16, scores); break;
        default: GGML_ABORT("mallard indexer prefill: unsupported head count %d", HI);
    }
    CUDA_CHECK(cudaGetLastError());
}
