#!/usr/bin/env bash
# The cost measurements behind the accuracy-cost figures and the efficiency numbers of the paper: for Qwen3-8B, Llama-3-8B-Instruct
# and OLMo-2-7B-Instruct, every method at its setting of the paper (lofar/settings.py) on one prompt of 128k tokens at batch size 1.
#
#   bash scripts/reproduce_cost.sh [--gpus 0] [--model NAME] [--steps cost,roofline]
#
# Steps, per model (--steps: default both):
#   cost       bench/method_cost.py: prefill seconds, decode milliseconds per token and the keys and values stored, for the eight
#              methods; medians of three runs after a warm-up run             -> <results>/cost/<model>_T131072.json
#   roofline   bench/decode_roofline.py: the bytes a decode step reads and the time it takes, for plain attention and LoFaR
#                                                                             -> <results>/cost/<model>_roofline.json
#
# Everything runs on ONE GPU, the first of --gpus, one model after the other: a time taken next to another job is not a
# measurement.  The GPU and the CPUs of the machine should be otherwise idle (the host load average is stored with every
# measurement, and the roofline step waits up to 90 s for the GPU to be free of other processes, then stops).
# --model NAME: only qwen3-8b, llama3-8b-instruct or olmo2-7b-instruct.  With plain attention the keys and values of one 128k
# prompt of OLMo-2-7B-Instruct alone take 72 GB of GPU memory.
#
# A method that a cost file already holds is not measured again: delete the file to measure anew.
# Before: scripts/setup_env.sh and scripts/prepare_data.sh.  Results: $LOFAR_OUT (default <repo>/outputs).  After:
# scripts/make_tables_figures.sh (analysis/fig_pareto.py draws the figures, analysis/experiment_numbers.py prints the numbers).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
GPUS=0
MODEL=""
STEPS=cost,roofline
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
MODELS="qwen3-8b llama3-8b-instruct olmo2-7b-instruct"
case "$MODEL" in
  "") ;;
  qwen3-8b|llama3-8b-instruct|olmo2-7b-instruct) MODELS=$MODEL ;;
  *) echo "the cost is measured for: $MODELS (see --help)" >&2; exit 2 ;;
esac
for s in ${STEPS//,/ }; do
  case "$s" in cost|roofline) ;; *) echo "unknown step: $s (see --help)" >&2; exit 2 ;; esac
done
has() { case ",$STEPS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
GPU=${GPUS%%,*}
echo "cost measurement on one GPU: GPU $GPU$([ "$GPU" = "$GPUS" ] || echo " (the first of --gpus $GPUS; the others are not used)"); keep it and the CPUs otherwise idle"

for m in $MODELS; do
  if has cost; then CUDA_VISIBLE_DEVICES=$GPU "$PY" bench/method_cost.py run --model "$m"; fi
  if has roofline; then CUDA_VISIBLE_DEVICES=$GPU "$PY" bench/decode_roofline.py --model "$m"; fi
done
echo "cost measurements done; figures and numbers: scripts/make_tables_figures.sh"
