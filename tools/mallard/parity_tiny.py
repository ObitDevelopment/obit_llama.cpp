#!/usr/bin/env python3
"""CPU parity of llama.cpp's `mallard` arch against the Mallard HF reference (trust_remote_code), on a tiny random model.

    python tools/mallard/parity_tiny.py --release <Mallard release dir> --tok <Qwen3.5 tokenizer dir> \\
        --work /path/to/scratch [--bin build/bin]

Builds the release's own tiny test model (tests/test_parity_tiny.py: 12 layers, full attention at 3 / 7 / 11 with
ranks 64 / 96 / 32, 4 kv groups, head_dim 128, rope 32, indexer 4 x 64, DSA k = 24) with the real Qwen3.5 vocabulary,
exports it with export_mallard.py, converts it with convert_hf_to_gguf.py (F32 and F16) and compares llama.cpp's
logits with the reference's, fp32 on both sides, for sequences shorter and longer than k, as a one-shot prefill, a
chunked prefill and token-by-token decode. Cache modes:

  exact    reference cache stored as fp32 (q4 / fp8 packing patched out)  vs  LLAMA_MALLARD_KV_EXACT=1 -ctk f32 -ctv f32
  q4       reference q4_1 latent + fp32 indexer keys                      vs  LLAMA_MALLARD_KV_EXACT=1 -ctk q4_1 -ctv f32
  default  reference as shipped (q4_1 latent, FP8 E4M3 indexer keys)      vs  llama.cpp defaults (q4_1 latent, q8_0 keys)
  fp8      reference as shipped                                           vs  q4_1 latent + emulated FP8 keys (-ix fp8emu)

Two model variants: `full` (the tiny release as exported) and `attn` (the same with every Gated-DeltaNet out_proj
zeroed, so the comparison sees the converted attention without the upstream qwen35 GDN numerics). A `floor` row runs
the unconverted tiny Qwen3.5 base through the upstream qwen35 arch for scale. The gate (exit code) is the `attn`
variant: exact cache max |logit diff| <= 1e-4 and top-1 agreement 1.0, fp8 cache mean KL <= 1e-4.

Prints one line per case (max |logit diff|, mean / max KL(ref || llama.cpp), top-1 agreement) and a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def run(cmd, env=None):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:] + p.stderr[-4000:])
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")
    return p


def build_release(a, work):
    """the tiny HF Mallard release dir (export_mallard.export of the release test's tiny base + records)."""
    out = os.path.join(work, "release")
    if os.path.exists(os.path.join(out, "config.json")):
        return out
    import shutil
    import test_parity_tiny as TP   # noqa: E402  (the release's tiny-model builders)
    import export_mallard as X      # noqa: E402
    from kv_mla.hf_glue import load_model
    import torch
    base = TP.make_tiny_vlm(os.path.join(work, "base"), vocab=a.vocab)
    for fn in X.COPY_FILES:
        src = os.path.join(a.tok, fn)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(base, fn))
    m32 = load_model(base, device="cpu", dtype=torch.float32, attn_impl="sdpa")
    paths = TP.make_records(m32, work)
    del m32
    X.export(base, paths["e1"], paths["ixr"], paths["heal"], out, ranks=TP.RANKS,
             e1_sha1=X.file_hash(paths["e1"], "sha1"), ixr_md5=X.file_hash(paths["ixr"], "md5"),
             heal_md5=X.file_hash(paths["heal"], "md5"), base_pins=None, shard_gb=0.05, index_topk=TP.K_TINY)
    return out


def attn_only(release, work):
    """a copy of the release with every Gated-DeltaNet layer's out_proj zeroed: the GDN layers then add nothing to
    the residual stream, which takes llama.cpp's upstream qwen35 GDN numerics (see the floor row) out of the
    comparison and leaves the converted attention, FFNs and norms."""
    import glob
    import shutil
    import torch
    from safetensors.torch import load_file, save_file
    out = os.path.join(work, "release-attn")
    if not os.path.exists(os.path.join(out, "config.json")):
        shutil.copytree(release, out, dirs_exist_ok=True)
        for f in glob.glob(os.path.join(out, "*.safetensors")):
            t = load_file(f)
            for n in t:
                if "linear_attn.out_proj" in n:
                    t[n] = torch.zeros_like(t[n])
            save_file(t, f, metadata={"format": "pt"})
    return out


def convert(src, work, outtype, tag, extra=()):
    path = os.path.join(work, f"{tag}-{outtype}.gguf")
    if not os.path.exists(path):
        run([sys.executable, os.path.join(ROOT, "convert_hf_to_gguf.py"), src, "--outtype", outtype,
             "--outfile", path, *extra])
    return path


# ------------------------------------------------------------------------------------------------ reference cache modes
def patch_cache(attn_cls, mode, mod):
    """mode 'exact': the cache holds fp32 c / k_rope / s / k_I; 'q4': q4_1 latent records, fp32 indexer keys;
    'default': as shipped."""
    import torch
    if not hasattr(attn_cls, "_orig_pack"):
        attn_cls._orig_pack, attn_cls._orig_unpack = attn_cls.pack, attn_cls.unpack
    if mode in ("default", "fp8"):
        attn_cls.pack, attn_cls.unpack = attn_cls._orig_pack, attn_cls._orig_unpack
        return

    def pack(self, c, k_rope, s, ki):
        B, T = c.shape[:2]
        if mode == "exact":
            m = torch.cat([c.float(), k_rope.float().reshape(B, T, -1), s.float()], dim=-1)
        else:
            m = attn_cls._orig_pack(self, c, k_rope, s, ki)[0]
        return m, ki.float()

    def unpack(self, m, i):
        B, S = m.shape[:2]
        if mode == "exact":
            r, n = self.r, self.G * self.rot
            return m[..., :r], m[..., r:r + n].reshape(B, S, self.G, self.rot), m[..., r + n:], i
        nc = (self.r // mod.Q4_GROUP) * mod.Q4_BLOCK
        nr = (self.G * self.rot // mod.Q4_GROUP) * mod.Q4_BLOCK
        c = mod.q4_unpack(m[..., :nc])
        kr = mod.q4_unpack(m[..., nc:nc + nr].reshape(B, S, self.G, nr // self.G))
        s = m[..., nc + nr:].contiguous().view(torch.float32)
        return c, kr, s, i

    attn_cls.pack, attn_cls.unpack = pack, unpack


def ref_logits(model, ids, chunk):
    import torch
    past, out = None, []
    with torch.no_grad():
        for lo in range(0, len(ids), chunk):
            hi = min(len(ids), lo + chunk)
            o = model.model(input_ids=torch.tensor(ids[lo:hi])[None], position_ids=torch.arange(lo, hi)[None],
                            past_key_values=past, use_cache=True)
            past = o.past_key_values
            out.append(model.lm_head(o.last_hidden_state[0]).float())
    return torch.cat(out, 0).numpy()


def llama_logits(a, gguf, ids, chunk, ctk, ctv, exact, work, n_vocab, ix=None):
    tok = os.path.join(work, "tokens.i32")
    np.asarray(ids, dtype=np.int32).tofile(tok)
    out = os.path.join(work, "logits.f32")
    env = dict(os.environ)
    env.pop("LLAMA_MALLARD_KV_EXACT", None)
    if exact:
        env["LLAMA_MALLARD_KV_EXACT"] = "1"
    run([os.path.join(a.bin, "llama-mallard-logits"), "-m", gguf, "-i", tok, "-o", out, "-c", str(chunk),
         "-ctk", ctk, "-ctv", ctv, "-t", str(a.threads), "-ngl", str(a.ngl), *(("-ix", ix) if ix else ())], env=env)
    return np.fromfile(out, dtype=np.float32).reshape(len(ids), n_vocab)


def stats(lr, ll):
    def logsm(x):
        x = x.astype(np.float64)
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    pr, pl = logsm(lr), logsm(ll)
    kl = np.clip((np.exp(pr) * (pr - pl)).sum(-1), 0, None)
    return {"max_abs": float(np.abs(lr - ll).max()), "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
            "top1": float((lr.argmax(-1) == ll.argmax(-1)).mean())}


# ------------------------------------------------------------------------------------------------ FP8 vs Q8_0
def key_format_error(keys):
    """relative RMS error of FORMAT.md's FP8 E4M3 + fp16 absmax-scale indexer keys vs ggml q8_0 (32-blocks, fp16 d)."""
    import torch
    x = torch.as_tensor(keys, dtype=torch.float32)
    a = x.abs().amax(-1, keepdim=True)
    s = (a / 448.0).half().float()
    s = torch.where(s == 0, torch.ones_like(s), s)
    fp8 = (x / s).to(torch.float8_e4m3fn).float() * s
    xb = x.reshape(*x.shape[:-1], -1, 32)
    d = (xb.abs().amax(-1, keepdim=True) / 127.0).half().float()
    q = torch.where(d == 0, torch.zeros_like(xb), torch.round(xb / torch.where(d == 0, torch.ones_like(d), d)))
    q8 = (q * d).reshape(x.shape)
    rms = lambda e: float(e.pow(2).mean().sqrt() / x.pow(2).mean().sqrt())
    return {"fp8_e4m3_rel_rms": rms(fp8 - x), "q8_0_rel_rms": rms(q8 - x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=os.environ.get("MALLARD_RELEASE"), help="Mallard release dir (modeling_mallard.py, export_mallard.py, tests/)")
    ap.add_argument("--tok", required=True, help="Qwen3.5 tokenizer dir (tokenizer.json, tokenizer_config.json, ...)")
    ap.add_argument("--work", required=True, help="scratch dir for the tiny model and GGUFs")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "bin"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ngl", type=int, default=0, help="llama.cpp GPU layers (a CUDA build: 99)")
    ap.add_argument("--vocab", type=int, default=248320, help="tiny model vocab (the tokenizer's: Qwen3.5 248320)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--block-fla", action="store_true",
                    help="hide flash-linear-attention (its Triton GDN kernels fail on CPU tensors; FORMAT.md section 6)")
    a = ap.parse_args()
    if a.block_fla:
        sys.modules["fla"] = None      # importlib.util.find_spec("fla") -> None: transformers takes the torch GDN path
    if not a.release:
        ap.error("--release (or MALLARD_RELEASE) is required")
    os.makedirs(a.work, exist_ok=True)
    os.environ.setdefault("TMPDIR", a.work)
    os.environ["HF_MODULES_CACHE"] = os.path.join(a.work, "hf_modules")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(a.release)))
    sys.path[:0] = [os.path.join(a.release, "tests"), a.release, os.path.join(repo, "scripts")]

    import torch
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM

    release = build_release(a, a.work)
    k = json.load(open(os.path.join(release, "config.json")))["index_topk"]
    rng = np.random.default_rng(7)
    seqs = {"short": rng.integers(0, 200000, k - 4).tolist(), "long": rng.integers(0, 200000, 160).tolist()}
    res, failed = [], False

    def report(row):
        res.append(row)
        print(f"{row['model']:5s} {row['cache']:8s} {row['weights']:4s} {row['seq']:5s} T={row['T']:3d} "
              f"{row['run']:8s} max|d|={row['max_abs']:.3e} KL mean={row['mean_kl']:.3e} max={row['max_kl']:.3e} "
              f"top1={row['top1']:.4f}", flush=True)

    # the floor: the unconverted tiny Qwen3.5 base, upstream qwen35 arch vs transformers
    from transformers import Qwen3_5ForConditionalGeneration
    base = Qwen3_5ForConditionalGeneration.from_pretrained(os.path.join(a.work, "base"), dtype=torch.float32).eval()
    with torch.no_grad():
        lr = base(input_ids=torch.tensor(seqs["long"])[None]).logits[0].float().numpy()
    del base
    ll = llama_logits(a, convert(os.path.join(a.work, "base"), a.work, "f32", "qwen35-base", ("--no-mtp",)),
                      seqs["long"], len(seqs["long"]), "f16", "f16", False, a.work, lr.shape[1])
    report({"model": "floor", "cache": "-", "weights": "f32", "seq": "long", "T": len(seqs["long"]), "k": k,
            "run": "prefill", **stats(lr, ll)})

    variants = {"attn": attn_only(release, a.work), "full": release}
    llama_cfg = {"exact": ("f32", "f32", True, None), "q4": ("q4_1", "f32", True, None),
                 "default": ("f16", "f16", False, None), "fp8": ("f16", "f16", False, "fp8emu")}
    for vname, vdir in variants.items():
        ggufs = {t: convert(vdir, a.work, t, f"tiny-{vname}") for t in ("f32", "f16")}
        model = AutoModelForCausalLM.from_pretrained(vdir, trust_remote_code=True, dtype=torch.float32).eval()
        # the whole-cache read for one-token steps too: the release's gathered decode reads
        # records through unpack_m / fp8_unpack, which patch_cache's exact / q4 modes do not replace
        model.config.mallard_reference_decode = True
        attn_cls = type(model.model.layers[3].self_attn)
        mod = sys.modules[attn_cls.__module__]
        n_vocab = model.lm_head.weight.shape[0]
        for mode, (ctk, ctv, exact, ix) in llama_cfg.items():
            patch_cache(attn_cls, mode, mod)
            for sname, ids in seqs.items():
                chunks = {"prefill": len(ids), "chunk7": 7, "decode": 1} if sname == "short" else \
                         {"prefill": len(ids), "chunk48": 48, "decode": 1}
                for cname, chunk in chunks.items():
                    lr = ref_logits(model, ids, chunk)
                    for wt, gguf in ggufs.items():
                        if wt != "f32" and (mode != "exact" or vname != "full"):
                            continue
                        ll = llama_logits(a, gguf, ids, chunk, ctk, ctv, exact, a.work, n_vocab, ix)
                        report({"model": vname, "cache": mode, "weights": wt, "seq": sname, "T": len(ids), "k": k,
                                "run": cname, **stats(lr, ll)})
                        st = res[-1]
                        # the gate: with the GDN layers out, exact-cache fp32 logits must match to fp32 noise
                        # (max |d| <= 1e-4), and the emulated FP8 keys must select what the reference's FP8 keys
                        # select: mean KL <= 1e-4 (the q8_0-vs-FP8 `default` rows sit at 1.8e-3). The fp8 bar is not
                        # a max |d| one: its q4_1 latent turns fp32 noise into whole-step code flips whenever a value
                        # lands within ~1e-6 of a half-way point (one such flip, layer 7 position 90, 1.9e-6 steps
                        # from the tie, takes token-by-token decode from 6e-5 to 0.16 max |d| at KL 4e-6)
                        if vname == "attn" and mode == "exact" and (st["max_abs"] > 1e-4 or st["top1"] < 1.0):
                            failed = True
                        # no top-1 term for fp8: the reference against itself with 1e-5 relative noise on its MLP
                        # outputs gives top-1 0.96-0.99 (max |d| 0.18-0.39, KL 1.6-5e-5) on this near-flat tiny model
                        # (logit std 0.23), and the CUDA build's fp32 roundoff sits at that level
                        if vname == "attn" and mode == "fp8" and st["mean_kl"] > 1e-4:
                            failed = True
        patch_cache(attn_cls, "default", mod)

    # indexer-key formats on the tiny model's own keys (k_I of layer 3 over the long sequence)
    with torch.no_grad():
        h = model.model.embed_tokens(torch.tensor(seqs["long"]))
        keys = model.model.layers[3].self_attn.indexer.k_proj(h)
    kf = {"tiny_keys": key_format_error(keys), "gaussian": key_format_error(torch.randn(4096, 128))}
    print("indexer key formats:", json.dumps(kf))

    summary = {"cases": res, "key_formats": kf, "gate_pass": not failed}
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=2)
    print("MALLARD-PARITY", "OK" if not failed else "FAIL")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
