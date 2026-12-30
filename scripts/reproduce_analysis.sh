#!/usr/bin/env bash
# The analysis experiments of the paper: what each group of RoPE bands does inside and beyond the training window.
#
#   bash scripts/reproduce_analysis.sh [--gpus 0,1,2,3] [--only PART[,PART...]] [--model NAME]
#
# Parts, run in this order (--only: default all):
#   heads      DuoAttention gates per query head (Qwen3-8B, Qwen3-4B, Llama-3-8B-Instruct), then the band statistics and the
#              random-phase runs per set of heads, the needle experiment (Qwen3-8B, Qwen3-4B) and the sink histogram (Qwen3-8B).
#              Gate training takes one to two hours per model on one GPU.
#   inwindow   tools/static_attn: removal, random phase and static term of every band group in the recent and the far field,
#              inside the training window: Llama-3-8B-Instruct, Qwen3-8B, Gemma-2-9B, Jet-Nemotron-4B through the engine,
#              Qwen3.5-9B and Gemma-4-12B through their Hugging Face layers; then, on the two dense models, the static term in the
#              streaming and in the retrieval heads only (needs the gates of `heads`).
#   prior      tools/static_prior: the heads whose attention varies least across inputs, their fitted position-only pattern
#              and the same pattern with the distance profile taken from the closed form, by the share of heads replaced
#              (Llama-3-8B-Instruct, Qwen3-8B; windows of 512 tokens, about half an hour per model)
#   check      the fast path of the interventions against a float32 reference, per model (the agreement the appendix quotes)
#   pin128k    the random-phase experiment at 128k with the far low-frequency bands held at the recent-field distance
#              (Llama-3-8B-Instruct, Qwen3-8B)
#   farbands   tools/far_bands.py: the far high- and mid-frequency bands kept or dropped, perplexity along 1M tokens and RULER at
#              128k (Llama-3-8B-Instruct, Qwen3-8B), and on Llama-3 RULER with the calibration at c = 0.5 and c = 2 (the
#              variable-tracking numbers of the experiments text); this part uses every GPU given for one model at a time
#
# --model NAME: only the runs of this model (a registry name, Qwen/Qwen3.5-9B or google/gemma-4-12B).
# Apart from farbands every run takes one GPU; the runs of a part are spread over --gpus.  Results resume from their files.
#
# Before: scripts/prepare_data.sh --analysis; scripts/setup_env.sh --extras for Jet-Nemotron-4B and Qwen3.5-9B.  Qwen3.5-9B and
# Gemma-4-12B are downloaded by transformers at first use.  Results go to $LOFAR_OUT (default <repo>/outputs); the tables are
# written by scripts/make_tables_figures.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
GPUS=0
ONLY=heads,inwindow,prior,check,pin128k,farbands
MODEL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    -h|--help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
for part in ${ONLY//,/ }; do
  case "$part" in heads|inwindow|prior|check|pin128k|farbands) ;; *) echo "unknown part: $part (see --help)" >&2; exit 2 ;; esac
done
has() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
models() { local m; for m in "$@"; do if [ -z "$MODEL" ] || [ "$MODEL" = "$m" ]; then echo "$m"; fi; done; }
IFS=, read -ra GPU <<< "$GPUS"

# stage CMD...: independent one-GPU commands spread over the GPUs; each GPU runs its share in order.  Fails if a command failed.
stage() {
  local n=${#GPU[@]} i rc=0 pids=()
  [ $# -gt 0 ] || return 0
  for i in "${!GPU[@]}"; do
    (
      j=0
      for cmd in "$@"; do
        if [ $((j % n)) -eq "$i" ]; then
          echo "[gpu ${GPU[$i]}] $cmd"
          CUDA_VISIBLE_DEVICES=${GPU[$i]} bash -c "$cmd"
        fi
        j=$((j + 1))
      done
    ) &
    pids+=($!)
  done
  for i in "${pids[@]}"; do wait "$i" || rc=1; done
  return $rc
}

DENSE="llama3-8b-instruct qwen3-8b"
SA="$PY tools/static_attn/static_attn.py"

if has heads; then
  "$PY" -m lofar.data prepare --only heads
  cmds=()
  for m in $(models qwen3-8b qwen3-4b); do cmds+=("$PY tools/heads.py duo --model $m --per_query --tag duoq"); done
  for m in $(models llama3-8b-instruct); do cmds+=("$PY tools/heads.py duo --model $m --per_query --tag duoq --ctx_max 7500"); done
  stage "${cmds[@]+"${cmds[@]}"}"
  cmds=()
  for m in $(models qwen3-8b qwen3-4b llama3-8b-instruct); do
    cmds+=("$PY tools/stream_static.py stats --model $m && $PY tools/stream_static.py scramble --model $m")
  done
  for m in $(models qwen3-8b qwen3-4b); do cmds+=("$PY tools/needle_fine.py --model $m"); done
  for m in $(models qwen3-8b); do cmds+=("$PY tools/heads.py sinkhist --model $m"); done
  stage "${cmds[@]+"${cmds[@]}"}"
fi

if has inwindow; then
  cmds=()
  for m in $(models llama3-8b-instruct qwen3-8b gemma2-9b-it jet-nemotron-4b Qwen/Qwen3.5-9B google/gemma-4-12B); do
    cmds+=("$SA --model $m --conds all")
  done
  stage "${cmds[@]+"${cmds[@]}"}"
  # the static term and the removal in one half (or one tenth) of the heads; the calibration means of the runs above are reused
  HEAD_CONDS=none
  for g in high mid highmid low all; do HEAD_CONDS+=",near_${g}_static,near_${g}_drop"; done
  HEAD_CONDS+=",far_low_static,far_low_drop"
  cmds=()
  for m in $(models $DENSE); do
    for h in streaming retrieval streaming10 retrieval10; do cmds+=("$SA --model $m --heads $h --conds $HEAD_CONDS"); done
  done
  stage "${cmds[@]+"${cmds[@]}"}"
fi

if has prior; then
  cmds=()
  SP="$PY tools/static_prior/static_prior.py"
  for m in $(models $DENSE); do cmds+=("$SP stats --model $m && $SP ppl --model $m"); done
  stage "${cmds[@]+"${cmds[@]}"}"
fi

if has check; then
  cmds=()
  for m in $(models llama3-8b-instruct qwen3-8b gemma2-9b-it jet-nemotron-4b); do cmds+=("$SA --model $m --check"); done
  for m in $(models $DENSE); do cmds+=("$SA --model $m --pin --check"); done
  stage "${cmds[@]+"${cmds[@]}"}"
fi

if has pin128k; then
  cmds=()
  for m in $(models $DENSE); do cmds+=("$SA --model $m --pin"); done
  stage "${cmds[@]+"${cmds[@]}"}"
fi

if has farbands; then
  for m in $(models $DENSE); do
    "$PY" tools/far_bands.py --model "$m" --gpus "$GPUS"
  done
fi
echo "analysis experiments done; tables: scripts/make_tables_figures.sh"
