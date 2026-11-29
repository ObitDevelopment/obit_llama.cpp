#pragma once

// Obit Mallard cache-format helpers shared by the model graph (mallard.cpp) and tools/mallard/mallard-cachefmt.cpp
// (the byte / bit-equality test against release/mallard/modeling_mallard.py's packers). ggml only.

#include "ggml.h"

#include <cstdint>

// round an f32 tensor to bf16 values (round to nearest even), kept in f32: the reference's bf16 activations
static inline ggml_tensor * mallard_bf16(ggml_context * ctx, ggml_tensor * x) {
    return ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_BF16), GGML_TYPE_F32);
}

// FORMAT.md's indexer key format, emulated in fp32 (the parity reference mode, LLAMA_MALLARD_IX_CACHE=fp8emu):
// sigma = fp16(absmax / 448) (1 when 0), codes = E4M3(x / sigma) rounded to nearest, value = code * sigma. A code has
// at most 4 significant bits and sigma 11, so the value is exact in fp32. E4M3 rounding: 4 significant bits by a
// Veltkamp split (c = y (2^20 + 1), hi = c - (c - y)) for |y| > 2^-6, multiples of 2^-9 ((y + 1.5 2^14) - 1.5 2^14)
// for the subnormal range, saturating at 448. Every step is a separate correctly rounded fp32 op, so on the CPU this
// is bit-exact with the reference's packing (tools/mallard/test_cachefmt.py). ggml-cuda's division is IEEE (__fdiv_rn)
// in this tree despite -use_fast_math, so CUDA is expected to be bit-exact as well, except for fp32-subnormal inputs
// (fast-math flushes them to zero); test_cachefmt.py --dev gpu checks it on the device.
static inline ggml_tensor * mallard_fp8emu(ggml_context * ctx, ggml_tensor * x) {
    const int64_t d = x->ne[0];
    const int64_t n = ggml_nelements(x) / d;
    ggml_tensor * x2 = ggml_reshape_2d(ctx, ggml_cont(ctx, x), d, n);

    ggml_tensor * sig = ggml_pool_1d(ctx, ggml_abs(ctx, x2), GGML_OP_POOL_MAX, (int) d, (int) d, 0); // [1, n]
    sig = ggml_div(ctx, sig, ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), 448.0f));
    sig = ggml_cast(ctx, ggml_cast(ctx, sig, GGML_TYPE_F16), GGML_TYPE_F32);
    sig = ggml_add(ctx, sig, ggml_scale_bias(ctx, ggml_step(ctx, sig), -1.0f, 1.0f));               // 0 -> 1

    // round |y| and put the sign back (sign(y) in {-1, 0, 1}, as the reference: a negative y that rounds to 0 is -0)
    ggml_tensor * y  = ggml_div(ctx, x2, sig);
    ggml_tensor * ya = ggml_abs(ctx, y);
    ggml_tensor * c  = ggml_scale(ctx, ya, 1048577.0f);                                             // 2^20 + 1
    ggml_tensor * hi = ggml_sub(ctx, c, ggml_sub(ctx, c, ya));
    ggml_tensor * lo = ggml_scale_bias(ctx, ggml_scale_bias(ctx, ya, 1.0f, 24576.0f), 1.0f, -24576.0f);
    ggml_tensor * m  = ggml_step(ctx, ggml_scale_bias(ctx, ya, 1.0f, -1.0f / 64.0f));              // |y| > 2^-6
    ggml_tensor * q  = ggml_add(ctx, ggml_mul(ctx, hi, m), ggml_mul(ctx, lo, ggml_scale_bias(ctx, m, -1.0f, 1.0f)));
    q = ggml_mul(ctx, ggml_clamp(ctx, q, 0.0f, 448.0f), ggml_sgn(ctx, y));

    return ggml_reshape(ctx, ggml_mul(ctx, q, sig), x);
}

