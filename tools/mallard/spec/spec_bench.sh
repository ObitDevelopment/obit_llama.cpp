#!/bin/bash
# Speculative-decoding bench: acceptance (tau), decode speed and the greedy text, per config and prompt.
# The same prompts (prompts/: 3 code, 3 prose, 3 agentic tool-call turns, chat template, no-think) run with every
# config, so a Mallard GGUF and its Qwen floor are compared on equal terms.
#   spec_bench.sh <bin_dir> <out_dir> <tag> <target.gguf> <mtp.gguf|-> <config>...
#   config: off            llama-completion, no speculation (the speed and text reference)
#           mtpN           --spec-type draft-mtp, n_max N, draft = <mtp.gguf> (a qwen35 mtp-*.gguf)
#           mtpN-pP        the same with --spec-draft-p-min 0.P
# Env: NPRED (default 512), NCTX (8192), EXTRA (more flags for both binaries).
# Output: <out_dir>/<tag>/<config>__<prompt>.{out,err}; one line per run on stdout:
#   SB <tag> <config> <prompt> rc=<rc> secs=<s> | <decode speed> | <accept line>
set -uo pipefail
BIN=$1 OUT=$2 TAG=$3 TGT=$4 MTP=$5; shift 5
P=$(cd "$(dirname "$0")" && pwd)/prompts
NPRED=${NPRED:-512} NCTX=${NCTX:-8192}
mkdir -p "$OUT/$TAG"
common=(-m "$TGT" -n "$NPRED" -c "$NCTX" -b 4096 -ub 512 -ngl 99 --temp 0 --top-k 1 --seed 42)
for cfg in "$@"; do
  for pf in "$P"/*.txt; do
    name=$(basename "$pf" .txt); o=$OUT/$TAG/${cfg}__$name
    t0=$(date +%s.%N)
    case $cfg in
      off)
        "$BIN/llama-completion" "${common[@]}" -f "$pf" -no-cnv --no-display-prompt ${EXTRA:-} > "$o.out" 2> "$o.err" ;;
      mtp*)
        n=${cfg#mtp}; pm=""
        case $n in *-p*) pm="--spec-draft-p-min 0.${n#*-p}"; n=${n%%-p*};; esac
        [ "$MTP" != - ] || { echo "SB $TAG $cfg $name rc=99 no mtp gguf"; continue; }
        "$BIN/llama-speculative-simple" "${common[@]}" -f "$pf" -md "$MTP" -ngld 99 --spec-type draft-mtp \
          --spec-draft-n-max "$n" $pm ${EXTRA:-} > "$o.out" 2> "$o.err" ;;
      *) echo "SB $TAG $cfg $name rc=98 unknown config"; continue ;;
    esac
    rc=$?
    secs=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
    if [ "$cfg" = off ]; then
      sp=$(grep -a "eval time" "$o.err" | grep -av "prompt eval" | tail -1 | sed 's/.*=//')
      acc="-"
    else
      sp=$(grep -a "decoded .* tokens in" "$o.err" | tail -1 | sed 's/.*decoded/decoded/')
      acc="$(grep -aE "n_drafted|n_accept|accept  |mean acc len" "$o.err" | tail -4 | tr -s ' ' | tr '\n' ' ')"
    fi
    [ $rc = 0 ] || acc="$acc ERR $(grep -aiE 'error|abort|assert|failed' "$o.err" | head -2 | tr '\n' ' ')"
    echo "SB $TAG $cfg $name rc=$rc secs=$secs | $sp | $acc"
  done
done
