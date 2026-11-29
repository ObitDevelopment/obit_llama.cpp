#!/usr/bin/env python3
"""Byte / bit equality of llama.cpp's Obit Mallard cache quantisers with the reference packers.

The reference is release/mallard/modeling_mallard.py (FORMAT.md section 5): q4_pack (latent and rope keys, q4_1 group
32) and fp8_pack / fp8_unpack (indexer keys, FP8 E4M3 + fp16 scale). Their source is read out of that file (no
transformers import). llama-mallard-cachefmt runs the port's quantisers on one ggml device:

  q4    ggml_set_rows into a q4_1 tensor (the KV-cache write path)   vs q4_pack:          bytes equal
  fp8   mallard_fp8emu (the LLAMA_MALLARD_IX_CACHE=fp8emu graph)      vs fp8_unpack(pack): fp32 bits equal
  bf16  mallard_bf16 (the activation rounding before the quantisers) vs torch bfloat16:  fp32 bits equal

Inputs: random rows (bf16-valued, as the cache sees them, and raw fp32) at several scales, and adversarial blocks:
exact half-way codes (power-of-two and inexact steps), duplicated min / max, constant and all-zero blocks, fp16-subnormal
scales and minima, fp16 overflow, E4M3 ties (normal and subnormal), saturation past 448, scale underflow to 0, bf16
ties. It also reports how many q4 blocks ggml's stock rule (x * 1/d, + 0.5 truncation, d = 0 for a constant block)
would have got wrong, to show the cases discriminate.

  python tools/mallard/test_cachefmt.py --bin build/bin --release <Mallard release dir> [--dev gpu]

Exit 0 when every comparison is exact. fp32-subnormal inputs are reported but not gated on a GPU (-use_fast_math
flushes them to zero there)."""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch


def load_reference(release_dir):
    """the packers' source from modeling_mallard.py, exec'd with torch only."""
    path = os.path.join(release_dir, "modeling_mallard.py")
    tree = ast.parse(open(path).read(), path)
    want_fn = {"q4_pack", "q4_unpack", "round_e4m3", "fp8_pack", "fp8_unpack"}
    want_const = {"Q4_GROUP", "Q4_LEVELS", "Q4_BLOCK", "E4M3_MAX"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want_fn:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want_const for t in node.targets):
            body.append(node)
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    assert found == want_fn, f"modeling_mallard.py lacks {want_fn - found}"
    ns = {"torch": torch}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns


def bf16(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).bfloat16().float().numpy()


# ---------------------------------------------------------------------------------------------------- inputs
def q4_cases(rng):
    """name -> [rows, 256] float32 (8 blocks of 32 per row)."""
    C = {}
    for sc in (1e-3, 1.0, 37.0):
        x = rng.standard_normal((64, 256)).astype(np.float32) * sc
        C[f"randn_bf16_s{sc:g}"] = bf16(x)
        C[f"randn_f32_s{sc:g}"] = x
    C["heavy_tail_bf16"] = bf16(rng.standard_t(2, (64, 256)).astype(np.float32))

    blocks = []
    # exact half-way codes, power-of-two step: mn = 0, d = 2^-3, x = (k + 1/2) d (k = 0..14) and the ends
    for d, mn in ((2.0 ** -3, 0.0), (2.0 ** -4, -1.0), (2.0 ** 5, -96.0), (2.0 ** -12, 2.0 ** -6)):
        v = [mn, mn + 15 * d] + [mn + (k + 0.5) * d for k in range(15)] + [mn + k * d for k in range(15)]
        blocks.append(np.array(v, dtype=np.float32))
    # half-way points of an inexact step: mn = 0, mx = 1 (d = 1/15), x = fl((k + 1/2) * fl(1/15))
    d = np.float32(1.0) / np.float32(15.0)
    v = [0.0, 1.0] + [np.float32(k + 0.5) * d for k in range(15)] + [np.float32(k) * d for k in range(15)]
    blocks.append(np.array(v, dtype=np.float32))
    for lo, hi in ((-3.0, 4.5), (0.1, 0.7)):
        d = np.float32((np.float32(hi) - np.float32(lo)) / np.float32(15))
        v = [lo, hi] + [np.float32(lo) + np.float32(k + 0.5) * d for k in range(30)]
        blocks.append(np.array(v, dtype=np.float32))
    # duplicated min / max, two-valued blocks, constant and all-zero blocks
    blocks.append(np.array([-2.0] * 16 + [5.0] * 16, dtype=np.float32))
    blocks.append(np.array([1.5] * 31 + [1.5 + 2.0 ** -10], dtype=np.float32))
    blocks.append(np.full(32, 3.25, dtype=np.float32))
    blocks.append(np.full(32, -7.0, dtype=np.float32))
    blocks.append(np.zeros(32, dtype=np.float32))
    blocks.append(np.array([0.0] * 31 + [-0.0], dtype=np.float32))
    # fp16-subnormal step and minimum; a tiny range around a large offset
    blocks.append((rng.standard_normal(32) * 1e-6).astype(np.float32))
    blocks.append((rng.uniform(0, 1, 32) * 3e-5 + 1e-7).astype(np.float32))
    blocks.append((np.float32(1000.0) + rng.integers(0, 4, 32).astype(np.float32) * np.float32(2.0 ** -6)))
    # fp16 overflow of the minimum / step
    blocks.append(np.array([-70000.0, 70000.0] + list(rng.uniform(-7e4, 7e4, 30)), dtype=np.float32))
    blocks.append(np.array([60000.0, 65504.0] + list(rng.uniform(6e4, 6.5e4, 30)), dtype=np.float32))
    adv = np.stack([b[rng.permutation(32)] if i % 2 else b for i, b in enumerate(blocks)])
    n = (len(adv) + 7) // 8 * 8
    adv = np.concatenate([adv, np.zeros((n - len(adv), 32), np.float32)]).reshape(-1, 256)
    C["adversarial"] = adv
    C["adversarial_bf16"] = bf16(adv)
    sub = np.array([1e-40, -3e-41, 0.0, 2e-39] * 8, dtype=np.float32)
    C["f32_subnormal"] = np.tile(sub, (1, 8)).astype(np.float32)
    return C


def e4m3_values():
    v = [0.0]
    for e in range(-6, 9):
        for m in range(8):
            if e == -6:
                v.append(m * 2.0 ** -9)       # subnormals (e = -6 covers 0..7 * 2^-9) and the first normal binade
            v.append((1 + m / 8) * 2.0 ** e)
    v = sorted({x for x in v if x <= 448.0})
    return np.array(v, dtype=np.float64)


def fp8_cases(rng):
    """name -> [rows, 128] float32."""
    C = {}
    for sc in (1e-4, 1.0, 1e3):
        x = rng.standard_normal((64, 128)).astype(np.float32) * sc
        C[f"randn_bf16_s{sc:g}"] = bf16(x)
        C[f"randn_f32_s{sc:g}"] = x
    vals = e4m3_values()
    mids = ((vals[1:] + vals[:-1]) / 2).astype(np.float32)            # every E4M3 tie, normal and subnormal (sigma = 1)
    rows = []
    for i in range(0, len(mids), 126):
        r = np.zeros(128, np.float32)
        seg = mids[i:i + 126]
        r[:len(seg)] = seg * np.where(np.arange(len(seg)) % 2, -1, 1)
        r[126] = 448.0                                                  # amax 448: sigma = fp16(1) = 1 exactly
        rows.append(r)
    sat = rng.uniform(-1, 1, 128).astype(np.float32)
    sat[:4] = [448.0, 460.0, -500.0, 449.0]
    rows.append(sat)                                                    # x / sigma past 448: saturation
    a = np.float32(448.0 * (1 + 2.0 ** -12))                            # fp16(amax / 448) rounds down: x / sigma > 448
    r = rng.uniform(-1, 1, 128).astype(np.float32) * a
    r[0] = a
    r[1] = -a
    rows.append(r)
    rows.append(np.zeros(128, np.float32))                              # sigma 0 -> 1
    rows.append((rng.standard_normal(128) * 1e-12).astype(np.float32))  # fp16(amax / 448) underflows to 0 -> 1
    rows.append((rng.standard_normal(128) * 1e-3).astype(np.float32))   # fp16-subnormal sigma
    t = np.full(128, 0.5, np.float32)
    t[0] = 448.0
    rows.append(t)
    C["adversarial"] = np.stack(rows)
    C["f32_subnormal"] = np.tile(np.array([1e-40, -2e-39, 3e-38, 0.0], np.float32), (2, 32))
    return C


def bf16_cases(rng):
    x = rng.standard_normal(4096).astype(np.float32)
    b = x.view(np.uint32) & np.uint32(0xFFFF0000)
    ties = (b | np.uint32(0x8000)).view(np.float32)                    # exactly half-way between two bf16 values
    nt = (b | np.uint32(0x8001)).view(np.float32)
    big = np.array([3.0e38, -3.39e38, 65504.0, 1e-30, -1e-38], np.float32)
    return {"randn": x.reshape(-1, 128), "ties": np.concatenate([ties, nt]).reshape(-1, 128),
            "edge": np.tile(big, 128 // len(big) + 1)[:128].reshape(1, 128)}


# ---------------------------------------------------------------------------------------------------- ggml's stock rule
def ggml_stock_q4(x):
    """quantize_row_q4_1_ref as it was (and still is for weights): d = 0 for a constant block, codes (x - min) * (1/d) +
    0.5 truncated, fp32 math. Bytes [nb, 20]."""
    xb = x.reshape(-1, 32).astype(np.float32)
    mn = xb.min(1, keepdims=True)
    mx = xb.max(1, keepdims=True)
    d = ((mx - mn) / np.float32(15)).astype(np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):   # (informational only: 1/d overflows for subnormal d)
        idd = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
        t = np.nan_to_num((xb - mn) * idd + np.float32(0.5), nan=0.0, posinf=15.0)
        q = np.minimum(15, t.astype(np.float32).astype(np.int8)).astype(np.uint8)
        qs = q[:, :16] | (q[:, 16:] << 4)
        return np.concatenate([d.astype(np.float16).view(np.uint8), mn.astype(np.float16).view(np.uint8), qs], 1)


# ---------------------------------------------------------------------------------------------------- the port
def run_port(a, x, n, outs):
    with tempfile.TemporaryDirectory() as td:
        fi = os.path.join(td, "x.f32")
        np.ascontiguousarray(x, dtype=np.float32).tofile(fi)
        cmd = [os.path.join(a.bin, "llama-mallard-cachefmt"), "-i", fi, "-n", str(n), "-dev", a.dev]
        paths = {}
        for o in outs:
            paths[o] = os.path.join(td, o)
            cmd += [{"q4": "-oq", "q4d": "-oqd", "fp8": "-of", "bf16": "-ob"}[o], paths[o]]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            sys.stderr.write(p.stderr)
            raise SystemExit(f"llama-mallard-cachefmt failed ({p.returncode})")
        res = {}
        for o, f in paths.items():
            res[o] = np.fromfile(f, dtype=np.uint8 if o == "q4" else np.float32)
        return res, p.stderr.strip().splitlines()[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, help="directory with llama-mallard-cachefmt")
    ap.add_argument("--release", required=True, help="release/mallard (modeling_mallard.py)")
    ap.add_argument("--dev", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    R = load_reference(a.release)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(1)
    ok, report, device = True, {"dev": a.dev}, None

    def gated(name):
        return not (a.dev == "gpu" and name == "f32_subnormal")

    # q4_1
    rq = {}
    for name, x in q4_cases(rng).items():
        port, device = run_port(a, x, x.shape[1], ("q4", "q4d"))
        ref = R["q4_pack"](torch.from_numpy(x)).numpy().reshape(-1, 20)
        got = port["q4"].reshape(-1, 20)
        bad = np.nonzero((ref != got).any(1))[0]
        stock = int((ggml_stock_q4(x) != ref).any(1).sum())
        deq_ref = R["q4_unpack"](torch.from_numpy(ref.reshape(x.shape[0], -1).copy())).numpy().reshape(-1)
        deq_bits = int((deq_ref.view(np.uint32) != port["q4d"].view(np.uint32)).sum())
        rq[name] = {"blocks": len(ref), "byte_mismatch_blocks": len(bad), "stock_rule_mismatch_blocks": stock,
                    "read_back_bit_mismatches": deq_bits, "gated": gated(name)}
        if len(bad):
            i = int(bad[0])
            rq[name]["first"] = {"block": i, "x": x.reshape(-1, 32)[i].tolist(), "ref": ref[i].tolist(),
                                 "port": got[i].tolist()}
            if gated(name):
                ok = False
    report["q4_1"] = rq

    # fp8 (emulated values)
    rf = {}
    for name, x in fp8_cases(rng).items():
        port, device = run_port(a, x, x.shape[1], ("fp8",))
        ref = R["fp8_unpack"](R["fp8_pack"](torch.from_numpy(x))).numpy().reshape(-1)
        bad = np.nonzero(ref.view(np.uint32) != port["fp8"].view(np.uint32))[0]
        rf[name] = {"values": len(ref), "bit_mismatches": len(bad), "gated": gated(name)}
        if len(bad):
            i = int(bad[0])
            rf[name]["first"] = {"index": i, "x": float(x.reshape(-1)[i]), "ref": float(ref[i]),
                                 "port": float(port["fp8"][i])}
            if gated(name):
                ok = False
    report["fp8"] = rf

    # bf16 rounding
    rb = {}
    for name, x in bf16_cases(rng).items():
        port, device = run_port(a, x, x.shape[1], ("bf16",))
        ref = bf16(x).reshape(-1)
        nbad = int((ref.view(np.uint32) != port["bf16"].view(np.uint32)).sum())
        rb[name] = {"values": len(ref), "bit_mismatches": nbad}
        ok = ok and nbad == 0
    report["bf16"] = rb
    report["device"] = device
    report["pass"] = ok

    for sec in ("q4_1", "fp8", "bf16"):
        for name, r in report[sec].items():
            short = {k: v for k, v in r.items() if k != "first"}
            print(f"{sec:5s} {name:22s} {json.dumps(short)}")
            if "first" in r:
                print(f"      first mismatch: {json.dumps(r['first'])}")
    print(device)
    if a.json:
        json.dump(report, open(a.json, "w"), indent=2)
    print("MALLARD-CACHEFMT", "OK" if ok else "FAIL", a.dev)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
