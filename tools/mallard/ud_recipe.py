#!/usr/bin/env python3
"""Unsloth Dynamic 3.1 per-tensor quant recipes, mapped onto Obit Mallard.

Unsloth's Dynamic quants ("UD-*") choose a ggml type per tensor. This tool reads those choices from the GGUF headers
on the Hugging Face Hub (HTTP Range requests: only the header bytes, never the weights; no token needed), maps them
onto a Mallard GGUF and writes one `llama-quantize --tensor-type-file` list per quant.

    # 1. read the layouts (header bytes only; cached as JSON)
    python tools/mallard/ud_recipe.py fetch --repo unsloth/Qwen3.8-27B-GGUF --cache ud-cache
    python tools/mallard/ud_recipe.py fetch --repo unsloth/Qwen3.5-9B-GGUF  --cache ud-cache

    # 2. map them onto a Mallard GGUF (the converter's BF16 output; only its header is read)
    python tools/mallard/ud_recipe.py plan --mallard Obit-Mallard-1.0-9B-BF16.gguf --cache ud-cache \\
        --source unsloth/Qwen3.8-27B-GGUF --compare unsloth/Qwen3.5-9B-GGUF --name Obit-Mallard-1.0-9B --out recipes

    # 3. the imatrix: Unsloth's for the unchanged tensors, Mallard's own (GPU, see `plan`'s output) for the rest
    python tools/mallard/ud_recipe.py merge-imatrix --unsloth imatrix_unsloth.gguf --mallard imatrix-mallard.gguf \\
        --mallard-gguf Obit-Mallard-1.0-9B-BF16.gguf -o imatrix-merged.gguf

Mapping (see MALLARD.md, "Quantization"):
  * a tensor Mallard shares with Qwen3.5 takes Unsloth's type for the same tensor at the same relative depth: layer L
    of an n-layer Mallard maps to the source layer of the same kind (Gated-DeltaNet or full attention) whose L_s / (n_s
    - 1) is nearest L / (n - 1). Same depth and layout (Mallard-27B from the 27B source) is the identity.
  * Mallard's new attention tensors (attn_kv_a_mqa, attn_k_b, attn_v_b, indexer.*) take the highest precision Unsloth
    gives that layer's attention q / k / v / output, and at least --new-floor (default q8_0).
  * a type whose block size does not divide the tensor's rows falls back to a compatible type of at least as many
    bits (attn_k_b has 192 columns: 32-blocks only).

Credit: the per-tensor layouts are Unsloth's ("Unsloth Dynamic 3.1", https://unsloth.ai); this tool only reads them.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import struct
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "gguf-py"))

import gguf  # noqa: E402

HUB = "https://huggingface.co"
UA = "llama.cpp-ud-recipe/1.0"
CHUNK = 4 << 20

NEW_TENSORS = ("attn_kv_a_mqa", "attn_k_b", "attn_v_b", "indexer.attn_q_b", "indexer.attn_k", "indexer.proj")
ATTN_ROLES = ("attn_q", "attn_k", "attn_v", "attn_output")


# ------------------------------------------------------------------------------------------------ GGUF header via Range
class RangeBuffer:
    """the first bytes of a remote file, fetched in CHUNK-sized Range requests as the parser asks for them."""

    def __init__(self, url: str):
        self.url, self.buf, self.requests = url, bytearray(), 0

    def need(self, end: int):
        while len(self.buf) < end:
            lo = len(self.buf)
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{lo + CHUNK - 1}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"{self.url}: server ignored the Range request (HTTP {r.status})")
                data = r.read()
            self.requests += 1
            if not data:
                raise RuntimeError(f"{self.url}: unexpected end of file at {lo}")
            self.buf += data


class HeaderParser:
    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, src: RangeBuffer):
        self.src, self.pos = src, 0

    def read(self, n: int) -> bytes:
        self.src.need(self.pos + n)
        b = bytes(self.src.buf[self.pos:self.pos + n])
        self.pos += n
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.read(self.unpack("<Q")).decode("utf-8", errors="replace")

    def value(self, vtype: int, keep: bool):
        if vtype in self.SCALAR:
            return self.unpack(self.SCALAR[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            atype, n = self.unpack("<I"), self.unpack("<Q")
            if atype in self.SCALAR and not keep:
                self.read(n * struct.calcsize(self.SCALAR[atype]))
                return f"<array {n}>"
            items = [self.value(atype, keep) for _ in range(n)]
            return items if keep else f"<array {n}>"
        raise ValueError(f"unknown GGUF value type {vtype}")

    def parse(self) -> dict:
        if self.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, n_tensors, n_kv = self.unpack("<I"), self.unpack("<Q"), self.unpack("<Q")
        kv = {}
        for _ in range(n_kv):
            key = self.string()
            vtype = self.unpack("<I")
            keep = not key.startswith("tokenizer.")      # skip the vocabulary arrays, keep layer arrays
            kv[key] = self.value(vtype, keep)
        tensors = {}
        for _ in range(n_tensors):
            name = self.string()
            nd = self.unpack("<I")
            shape = [self.unpack("<Q") for _ in range(nd)]
            ttype = self.unpack("<I")
            self.unpack("<Q")                            # data offset
            tensors[name] = {"type": gguf.GGMLQuantizationType(ttype).name, "shape": shape}
        return {"version": version, "kv": kv, "tensors": tensors, "header_bytes": self.pos}


def hub_files(repo: str) -> list[dict]:
    req = urllib.request.Request(f"{HUB}/api/models/{repo}/tree/main?recursive=true", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return [x for x in json.load(r) if x.get("type") == "file"]


def layout_key(fname: str) -> str:
    """'Qwen3.8-27B-UD-Q4_K_XL.gguf' -> 'UD-Q4_K_XL'; split parts share the key."""
    base = os.path.basename(fname)
    base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".gguf", base)[:-len(".gguf")]
    m = re.search(r"((?:UD-)?(?:I?Q\d\w*|BF16|F16|F32))$", base)
    return m.group(1) if m else base


def cmd_fetch(a):
    os.makedirs(a.cache, exist_ok=True)
    files = [f for f in hub_files(a.repo) if f["path"].endswith(".gguf") and "mmproj" not in f["path"]
             and not f["path"].startswith(("MTP/", "BF16/")) and fnmatch.fnmatch(os.path.basename(f["path"]), a.pattern)]
    groups: dict[str, list[str]] = {}
    for f in sorted(files, key=lambda f: f["path"]):
        groups.setdefault(layout_key(f["path"]), []).append(f["path"])
    out_dir = os.path.join(a.cache, a.repo.replace("/", "__"))
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for key, paths in groups.items():
        dst = os.path.join(out_dir, f"{key}.json")
        if os.path.exists(dst) and not a.refresh:
            print(f"{key}: cached")
            continue
        merged = {"repo": a.repo, "files": paths, "kv": {}, "tensors": {}}
        for p in paths:
            src = RangeBuffer(f"{HUB}/{a.repo}/resolve/main/{p}")
            h = HeaderParser(src).parse()
            total += len(src.buf)
            merged["kv"].update({k: v for k, v in h["kv"].items() if not k.startswith("tokenizer.")})
            merged["tensors"].update(h["tensors"])
            print(f"{key}: {p}: {len(h['tensors'])} tensors, header {h['header_bytes'] / 1e6:.1f} MB "
                  f"({src.requests} range requests)")
        json.dump(merged, open(dst, "w"), indent=1)
    print(f"fetched {total / 1e6:.1f} MB of headers into {out_dir}")


# ------------------------------------------------------------------------------------------------ mapping
def bpw(tname: str) -> float:
    blk, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[tname]]
    return size * 8 / blk


def blck(tname: str) -> int:
    return gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[tname]][0]


# 32-element-block types, by bits, for tensors whose rows a 256-block type does not divide
BLOCK32 = ["Q4_0", "IQ4_NL", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "BF16", "F32"]


def fit(tname: str, ncols: int) -> str:
    if ncols % blck(tname) == 0:
        return tname
    for t in BLOCK32:
        if ncols % blck(t) == 0 and bpw(t) >= bpw(tname):
            return t
    return "BF16"


def split_name(name: str):
    m = re.match(r"blk\.(\d+)\.(.+)\.weight$", name)
    return (int(m.group(1)), m.group(2)) if m else (None, name[:-len(".weight")] if name.endswith(".weight") else name)


def layer_kinds(tensors: dict, n_layer: int) -> list[str]:
    """'recr' (Gated-DeltaNet: has ssm_out) or 'attn' per layer."""
    kinds = []
    for L in range(n_layer):
        kinds.append("recr" if f"blk.{L}.ssm_out.weight" in tensors else "attn")
    return kinds


def depth_map(kinds_dst: list[str], kinds_src: list[str]) -> list[int]:
    n, ns = len(kinds_dst), len(kinds_src)
    out = []
    for L, k in enumerate(kinds_dst):
        rel = L / max(1, n - 1)
        cands = [Ls for Ls, ks in enumerate(kinds_src) if ks == k]
        out.append(min(cands, key=lambda Ls: (abs(Ls / max(1, ns - 1) - rel), Ls)))
    return out


def block_count(layout: dict) -> int:
    arch = layout["kv"]["general.architecture"]
    return int(layout["kv"][f"{arch}.block_count"]) - int(layout["kv"].get(f"{arch}.nextn_predict_layers", 0) or 0)


def map_layout(mallard: dict, layout: dict, floor: str) -> dict[str, tuple[str, str]]:
    """-> {mallard tensor: (type, why)} for every quantizable Mallard tensor."""
    mt, st = mallard["tensors"], layout["tensors"]
    n, ns = mallard["n_layer"], block_count(layout)
    dmap = depth_map(layer_kinds(mt, n), layer_kinds(st, ns))
    plan = {}
    for name, info in mt.items():
        if len(info["shape"]) < 2 or not name.endswith(".weight"):
            continue
        L, role = split_name(name)
        ncols = info["shape"][0]
        if L is None:
            src = st.get(name)
            if src is None:
                raise KeyError(f"{name}: not in the source layout")
            plan[name] = (fit(src["type"], ncols), f"= {name}")
            continue
        Ls = dmap[L]
        if role in NEW_TENSORS:
            attn = [st[f"blk.{Ls}.{r}.weight"]["type"] for r in ATTN_ROLES if f"blk.{Ls}.{r}.weight" in st]
            best = max(attn + [floor], key=bpw)
            plan[name] = (fit(best, ncols), f"new: max(blk.{Ls} q/k/v/o {'/'.join(attn)}, floor {floor})")
            continue
        src = st.get(f"blk.{Ls}.{role}.weight")
        if src is None:
            raise KeyError(f"{name}: blk.{Ls}.{role}.weight not in the source layout")
        plan[name] = (fit(src["type"], ncols), f"= blk.{Ls}.{role}")
    return plan


def from_config(path: str) -> dict:
    """the tensors convert_hf_to_gguf.py writes for a Mallard HF config.json (names, ggml shapes), so a recipe can be
    planned before the BF16 GGUF exists. `plan --check-config` compares this against a converted GGUF."""
    c = json.load(open(path))
    D, V, F = c["hidden_size"], c["vocab_size"], c["intermediate_size"]
    H, G = c["num_attention_heads"], c["num_key_value_heads"]
    hd = c.get("head_dim") or D // H
    rot = int(c.get("mla_rope_dim") or hd * (c.get("rope_parameters") or {}).get("partial_rotary_factor", 0.25))
    nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
    HI, dI = c["index_n_heads"], c["index_head_dim"]
    ranks = {int(k): int(v) for k, v in c["mla_kv_ranks"].items()}
    t = {"token_embd.weight": [D, V], "output_norm.weight": [D]}
    if not c.get("tie_word_embeddings", False):
        t["output.weight"] = [D, V]
    for L, kind in enumerate(c["layer_types"]):
        b = f"blk.{L}."
        t[b + "attn_norm.weight"] = [D]
        t[b + "post_attention_norm.weight"] = [D]
        t[b + "ffn_gate.weight"], t[b + "ffn_up.weight"], t[b + "ffn_down.weight"] = [D, F], [D, F], [F, D]
        if kind == "full_attention":
            r = ranks[L]
            t.update({b + "attn_q.weight": [D, 2 * H * hd], b + "attn_q_norm.weight": [hd],
                      b + "attn_k.weight": [D, G * hd], b + "attn_k_norm.weight": [hd],
                      b + "attn_kv_a_mqa.weight": [D, r + G * rot], b + "attn_k_b.weight": [hd - rot, r, G],
                      b + "attn_v_b.weight": [r, hd, G], b + "attn_output.weight": [H * hd, D],
                      b + "indexer.attn_q_b.weight": [D, HI * dI], b + "indexer.attn_k.weight": [D, dI]})
        else:
            kdim, vdim = nk * dk, nv * dv
            t.update({b + "attn_qkv.weight": [D, 2 * kdim + vdim], b + "attn_gate.weight": [D, vdim],
                      b + "ssm_conv1d.weight": [c.get("linear_conv_kernel_dim", 4), 2 * kdim + vdim],
                      b + "ssm_dt.bias": [nv], b + "ssm_a": [nv], b + "ssm_beta.weight": [D, nv],
                      b + "ssm_alpha.weight": [D, nv], b + "ssm_norm.weight": [dv], b + "ssm_out.weight": [vdim, D]})
    return {"arch": "mallard", "n_layer": c["num_hidden_layers"],
            "tensors": {n: {"type": "BF16" if len(s) > 1 else "F32", "shape": s} for n, s in t.items()}}


def read_mallard(path: str) -> dict:
    return from_config(path) if path.endswith(".json") else read_local(path)


def read_local(path: str) -> dict:
    r = gguf.GGUFReader(path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    n_layer = int(r.fields[f"{arch}.block_count"].parts[-1][0])
    tensors = {t.name: {"type": t.tensor_type.name, "shape": [int(x) for x in t.shape]} for t in r.tensors}
    return {"arch": arch, "n_layer": n_layer, "tensors": tensors}


def nbytes(shape, tname) -> float:
    n = 1
    for s in shape:
        n *= s
    return n * bpw(tname) / 8


def cmd_plan(a):
    mallard = read_mallard(a.mallard)
    if a.check_config:
        want, got = from_config(a.check_config)["tensors"], read_local(a.mallard)["tensors"]
        bad = sorted(n for n in set(want) | set(got) if n not in want or n not in got
                     or want[n]["shape"] != got[n]["shape"])
        print(f"config vs GGUF: {len(got)} tensors, {len(bad)} mismatches {bad[:10]}")
        if bad:
            sys.exit(1)
    if mallard["arch"] != "mallard":
        print(f"warning: {a.mallard} is arch {mallard['arch']}, not mallard", file=sys.stderr)
    src_dir = os.path.join(a.cache, a.source.replace("/", "__"))
    cmp_dir = os.path.join(a.cache, a.compare.replace("/", "__")) if a.compare else None
    keys = sorted(f[:-5] for f in os.listdir(src_dir) if f.endswith(".json"))
    if a.only:
        keys = [k for k in keys if fnmatch.fnmatch(k, a.only)]
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    gguf_in = "<Mallard BF16 GGUF>" if a.mallard.endswith(".json") else a.mallard
    for key in keys:
        layout = json.load(open(os.path.join(src_dir, f"{key}.json")))
        plan = map_layout(mallard, layout, a.new_floor)
        arch = layout["kv"]["general.architecture"]
        ftype = gguf.LlamaFileType(int(layout["kv"].get("general.file_type", 7))).name.replace("MOSTLY_", "")
        if key.replace("UD-", "").startswith("Q8"):
            ftype = "Q8_0"      # the UD Q8 headers carry file_type Q4_K_M; every tensor is overridden either way
        qdir = os.path.join(a.out, key)
        os.makedirs(qdir, exist_ok=True)
        with open(os.path.join(qdir, "tensor-types.txt"), "w") as f:
            for name in sorted(plan, key=lambda n: (split_name(n)[0] if split_name(n)[0] is not None else -1, n)):
                f.write(f"^{re.escape(name)}$={plan[name][0].lower()}\n")
        with open(os.path.join(qdir, "plan.tsv"), "w") as f:
            f.write("tensor\ttype\tfrom\n")
            for name in sorted(plan):
                f.write(f"{name}\t{plan[name][0]}\t{plan[name][1]}\n")
        size = sum(nbytes(mallard["tensors"][n]["shape"], plan.get(n, (mallard["tensors"][n]["type"],))[0])
                   for n in mallard["tensors"])
        out_name = f"{a.name}-{key}.gguf" if a.name else f"{key}.gguf"
        cmd = (f"llama-quantize --imatrix IMATRIX --tensor-type-file {os.path.join(qdir, 'tensor-types.txt')} "
               f"{gguf_in} {out_name} {ftype}")
        model_line = ("MODEL=${MODEL:?set MODEL to the Mallard BF16 GGUF}" if a.mallard.endswith(".json")
                      else f"MODEL=${{MODEL:-{a.mallard}}}")
        open(os.path.join(qdir, "quantize.sh"), "w").write(
            f"#!/bin/sh\nset -e\nIMATRIX=${{IMATRIX:?set IMATRIX}}\n{model_line}\n"
            + cmd.replace("IMATRIX ", "\"$IMATRIX\" ", 1).replace(f" {gguf_in} ", " \"$MODEL\" ", 1) + "\n")
        row = {"ftype": ftype, "est_gib": size / 2**30, "n_overrides": len(plan), "command": cmd,
               "types": _hist(plan)}
        if cmp_dir and os.path.exists(os.path.join(cmp_dir, f"{key}.json")):
            row["vs_compare"] = compare(mallard, plan, json.load(open(os.path.join(cmp_dir, f"{key}.json"))))
        summary[key] = row
        print(f"{key:14s} {ftype:8s} ~{row['est_gib']:6.2f} GiB  {row['types']}")
        if "vs_compare" in row:
            c = row["vs_compare"]
            print(f"{'':14s} vs {a.compare} {key}: {c['same']} same, {c['higher']} higher, {c['lower']} lower "
                  f"(shared tensors); {c['by_role']}")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"\nwrote {len(summary)} recipes to {a.out}")
    print("imatrix: Unsloth's covers the tensors Mallard shares with Qwen3.5; Mallard's new tensors need their own:")
    print("  llama-imatrix -m " + gguf_in + " -f calibration_datav3.txt -o imatrix-mallard.gguf -ngl 99 -c 8192 "
          "-ub 512   # bartowski calibration_v3 (or tristandruyen calibration_v5); -c > index_topk (4096) so the "
          "indexer runs")
    print("  then: ud_recipe.py merge-imatrix --unsloth <imatrix_unsloth.gguf> --mallard imatrix-mallard.gguf ...")


def _hist(plan):
    h = {}
    for t, _ in plan.values():
        h[t] = h.get(t, 0) + 1
    return dict(sorted(h.items(), key=lambda kv: -bpw(kv[0])))


def compare(mallard, plan, old):
    """the mapped (V3.1) plan vs the compare repo's own layout for the same quant, on the tensors both have."""
    st = old["tensors"]
    res = {"same": 0, "higher": 0, "lower": 0, "by_role": {}}
    for name, (t, _) in plan.items():
        if name not in st:
            continue
        L, role = split_name(name)
        if role in NEW_TENSORS:
            continue
        o = st[name]["type"]
        k = "same" if bpw(t) == bpw(o) and t == o else ("higher" if bpw(t) >= bpw(o) else "lower")
        res[k] += 1
        if k != "same":
            r = res["by_role"].setdefault(role, {"higher": 0, "lower": 0, "pairs": {}})
            r[k] += 1
            pair = f"{o}->{t}"
            r["pairs"][pair] = r["pairs"].get(pair, 0) + 1
    return res


# ------------------------------------------------------------------------------------------------ imatrix merge
# Mallard tensors whose input is the full-attention layer's normalised hidden state h, as for the base's attn_k / attn_q:
# their imatrix column statistics (sum of x^2 over the calibration set, per input column) are those of attn_k
SAME_INPUT_AS_ATTN_K = ("attn_kv_a_mqa", "indexer.attn_q_b", "indexer.attn_k")


def cmd_merge_imatrix(a):
    """Unsloth's entries for the tensors Mallard shares with Qwen3.5 (same name), Mallard's own for the rest. Without a
    Mallard imatrix, the projections that read h (SAME_INPUT_AS_ATTN_K) borrow Unsloth's attn_k entry of their layer
    (same input; Mallard's residual stream differs from the base's only by the converted layers' outputs); attn_k_b /
    attn_v_b stay without one (8-bit types do not need it)."""
    mt = read_mallard(a.mallard_gguf)["tensors"]
    shared_roles = {"attn_q", "attn_output", "attn_k"}       # full-attention tensors with healed / changed inputs
    ru = gguf.GGUFReader(a.unsloth)
    rm = gguf.GGUFReader(a.mallard) if a.mallard else None

    def entries(r):
        d = {}
        for t in r.tensors:
            for suf in (".in_sum2", ".counts"):
                if t.name.endswith(suf):
                    d.setdefault(t.name[:-len(suf)], {})[suf] = t
        return d

    eu, em = entries(ru), (entries(rm) if rm else {})
    w = gguf.GGUFWriter(a.output, arch="imatrix")
    w.add_type("imatrix")
    for key in ("imatrix.chunk_count", "imatrix.chunk_size"):
        f = ru.fields.get(key)
        if f is not None:
            w.add_uint32(key, int(f.parts[-1][0]))
    datasets = []
    for r in (ru, rm):
        if r is not None and "imatrix.datasets" in r.fields:
            f = r.fields["imatrix.datasets"]
            datasets += [bytes(f.parts[i]).decode() for i in f.data]
    if datasets:
        w.add_array("imatrix.datasets", datasets)
    used = {"unsloth": 0, "unsloth-attn_k": 0, "mallard": 0, "missing": []}
    for name in sorted(mt):
        if len(mt[name]["shape"]) < 2 or not name.endswith(".weight") or "ssm_conv1d" in name \
                or name == "token_embd.weight":       # not matmul weights: llama-imatrix never records them
            continue
        L, role = split_name(name)
        is_new = role in NEW_TENSORS
        attn_layer = L is not None and f"blk.{L}.ssm_out.weight" not in mt
        prefer_mallard = is_new or (attn_layer and role in shared_roles and a.prefer_mallard_attn)
        src = None
        if prefer_mallard and name in em:
            src, tag = em[name], "mallard"
        elif not is_new and name in eu:
            src, tag = eu[name], "unsloth"
        elif name in em:
            src, tag = em[name], "mallard"
        elif role in SAME_INPUT_AS_ATTN_K and f"blk.{L}.attn_k.weight" in eu:
            src, tag = eu[f"blk.{L}.attn_k.weight"], "unsloth-attn_k"
        if src is None:
            used["missing"].append(name)
            continue
        used[tag] += 1
        for suf in (".in_sum2", ".counts"):
            t = src[suf]
            w.add_tensor(name + suf, t.data.copy(), raw_shape=list(reversed([int(x) for x in t.shape])))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.output}: {used['unsloth']} entries from Unsloth, {used['unsloth-attn_k']} borrowed from "
          f"Unsloth's attn_k (same input), {used['mallard']} from Mallard, {len(used['missing'])} missing")
    for n in used["missing"]:
        print(f"  missing: {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="read UD layouts from GGUF headers on the Hub (Range requests)")
    f.add_argument("--repo", required=True)
    f.add_argument("--cache", required=True)
    f.add_argument("--pattern", default="*.gguf", help="file-name glob (default every GGUF but mmproj / MTP)")
    f.add_argument("--refresh", action="store_true")
    p = sub.add_parser("plan", help="map the layouts onto a Mallard GGUF, write --tensor-type-file lists")
    p.add_argument("--mallard", required=True,
                   help="Mallard GGUF from convert_hf_to_gguf.py (BF16), or the Mallard HF config.json")
    p.add_argument("--check-config", default=None, help="config.json to validate against the --mallard GGUF")
    p.add_argument("--cache", required=True)
    p.add_argument("--source", default="unsloth/Qwen3.8-27B-GGUF", help="layout repo (Dynamic 3.1)")
    p.add_argument("--compare", default=None, help="report the plan's differences from this repo's layouts")
    p.add_argument("--only", default=None, help="quant-name glob, e.g. 'UD-*'")
    p.add_argument("--new-floor", default="Q8_0", help="minimum type for Mallard's new attention tensors")
    p.add_argument("--name", default=None, help="output file stem, e.g. Obit-Mallard-1.0-9B")
    p.add_argument("--out", required=True)
    m = sub.add_parser("merge-imatrix", help="Unsloth imatrix for shared tensors + Mallard imatrix for the rest")
    m.add_argument("--unsloth", required=True)
    m.add_argument("--mallard", default=None, help="imatrix computed on the Mallard model (llama-imatrix)")
    m.add_argument("--mallard-gguf", required=True)
    m.add_argument("--prefer-mallard-attn", action="store_true",
                   help="also take the full-attention layers' attn_q / attn_k / attn_output from the Mallard imatrix")
    m.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    {"fetch": cmd_fetch, "plan": cmd_plan, "merge-imatrix": cmd_merge_imatrix}[a.cmd](a)


if __name__ == "__main__":
    main()
