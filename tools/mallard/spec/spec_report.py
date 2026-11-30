#!/usr/bin/env python3
"""Summarize spec_bench.sh runs: per tag and config, pooled acceptance, decode speed, and whether the speculative
greedy text equals the tag's `off` text (speculation must not change greedy output; batched verify can still flip a
near-tie, so the matched prefix is reported too).
  python3 -I spec_report.py <out_dir> <sb_lines_file>
Strata: code_* / prose_* / agentic_* prompt files."""
import collections, os, re, sys

out_dir, sb_file = sys.argv[1], sys.argv[2]
prompts = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
RE_SB = re.compile(r"^SB (\S+) (\S+) (\S+) rc=(\d+) secs=([\d.]+) \| (.*?) \| (.*)$")
RE_DEC = re.compile(r"decoded +(\d+) tokens in +([\d.]+) seconds")
RE_EVAL = re.compile(r"([\d.]+) ms / +(\d+) (?:runs|tokens)")
RE_ND = re.compile(r"n_drafted = (\d+)")
RE_NA = re.compile(r"n_accept = (\d+)")


def gen_text(tag, cfg, name):
    p = os.path.join(out_dir, tag, f"{cfg}__{name}.out")
    if not os.path.exists(p):
        return None
    s = open(p, errors="replace").read()
    if cfg != "off":  # llama-speculative-simple echoes the prompt first
        tail = open(os.path.join(prompts, name + ".txt"), errors="replace").read().rstrip("\n")[-64:]
        i = s.find(tail)
        s = s[i + len(tail):] if i >= 0 else s
    s = s.rstrip()
    if s.endswith("[end of text]"):  # llama-completion marks EOS; llama-speculative-simple does not
        s = s[:-len("[end of text]")]
    return s.strip()


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0.0, 0, 0, 0]))
# [drafted, accepted, tokens, decode_s, runs, text_equal, failed]
for line in open(sb_file, errors="replace"):
    m = RE_SB.match(line.strip())
    if not m:
        continue
    tag, cfg, name, rc, secs, sp, acc = m.groups()
    stratum = name.split("_")[0]
    for key in (stratum, "ALL"):
        a = agg[(tag, cfg)][key]
        if rc != "0":
            a[6] += 1
            continue
        a[4] += 1
        if cfg == "off":
            e = RE_EVAL.search(sp)
            if e:
                a[2] += int(e.group(2)); a[3] += float(e.group(1)) / 1000
        else:
            d = RE_DEC.search(sp)
            if d:
                a[2] += int(d.group(1)); a[3] += float(d.group(2))
            nd, na = RE_ND.search(acc), RE_NA.search(acc)
            if nd and na:
                a[0] += int(nd.group(1)); a[1] += int(na.group(1))
            g, o = gen_text(tag, cfg, name), gen_text(tag, "off", name)
            if g is not None and o is not None and key == stratum:
                eq = g == o
                a[5] += eq
                if not eq:
                    print(f"TEXTDIFF {tag} {cfg} {name}: equal for {common_prefix(g, o)} of {len(o)} chars")
    # (text_equal is counted once per run, on the stratum row; ALL sums the strata below)

print("| tag | config | stratum | runs | fail | tok/s | vs off | accept | tau (1+acc/round) | greedy text = off |")
print("|---|---|---|---|---|---|---|---|---|---|")
for (tag, cfg) in sorted(agg):
    for key in ("code", "prose", "agentic", "ALL"):
        a = agg[(tag, cfg)].get(key)
        if not a:
            continue
        if key == "ALL":
            a[5] = sum(agg[(tag, cfg)][k][5] for k in ("code", "prose", "agentic") if k in agg[(tag, cfg)])
        tps = a[2] / a[3] if a[3] else 0
        off = agg.get((tag, "off"), {}).get(key)
        base = off[2] / off[3] if off and off[3] else 0
        ratio = f"{tps / base:.2f}x" if base and cfg != "off" else "-"
        accr = f"{a[1] / a[0]:.3f}" if a[0] else "-"
        # rounds = tokens accepted + rounds = n_predict; tau = tokens / rounds, rounds = tokens - accepted
        rounds = a[2] - a[1]
        tau = f"{a[2] / rounds:.2f}" if cfg != "off" and rounds > 0 else "-"
        teq = f"{a[5]}/{a[4]}" if cfg != "off" else "-"
        print(f"| {tag} | {cfg} | {key} | {a[4]} | {a[6]} | {tps:.1f} | {ratio} | {accr} | {tau} | {teq} |")
