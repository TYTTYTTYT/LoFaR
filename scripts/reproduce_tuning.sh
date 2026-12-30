#!/usr/bin/env bash
# The hyperparameter search of the paper on the validation set, round by round (docs/TUNING.md).
#
#   scripts/reproduce_tuning.sh --model NAME [--method NAME[,NAME...]] [--gpus 0,1,2,3] [--report-only] [--root DIR]
#
# configs/tuning/<model>/<method>.json holds the rounds of one search: every round lists its candidate settings and the set it runs
# on, the small validation set (270 prompts of 128k tokens) or the whole one (900).  For each method of the model the script runs
# the rounds of its file in order (tools/tune.py rounds), prints the ranking after every round, and at the end the setting the
# search arrives at next to the setting of the paper (lofar/settings.py).  A method without a file has no search on that model:
# its setting is a published one, the default, or follows from the target length, and the script only prints it.
#
#   --model NAME     olmo2-7b-instruct | llama3-8b-instruct | qwen3-8b | qwen3-235b-a22b | gemma2-9b-it | jet-nemotron-4b
#   --method LIST    of lofar,selfextend,dpe,jetlong,rerope,dca (default: all, in this order)
#   --gpus LIST      the GPUs of the runs (default 0); a job takes as many of them as the model's weights need
#   --report-only    run nothing: the rankings from the results that are present
#   --root DIR       the results folder (default $LOFAR_OUT/tune/<model>)
#
# Before: the model's weights and the validation data (python -m lofar.data prepare --models NAME) and OPENAI_API_KEY: GPT-4o
# judges the LongMemEval-style answers.  A DPE search with candidates that select key dimensions from the model's own statistics
# first writes these statistics (tools/dpe_dims.py, one GPU).  Results resume by prompt, so an interrupted run is started again as
# it was; --report-only needs neither the weights nor the key.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=; METHODS=lofar,selfextend,dpe,jetlong,rerope,dca; GPUS=0; REPORT=0; ROOT=
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --method) METHODS=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --report-only) REPORT=1; shift ;;
    --root) ROOT=$2; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
case "$MODEL" in
  olmo2-7b-instruct|llama3-8b-instruct|qwen3-8b|qwen3-235b-a22b|gemma2-9b-it|jet-nemotron-4b) ;;
  "") echo "--model is required (see --help)" >&2; exit 2 ;;
  *) echo "no search of the paper uses the model $MODEL (see --help)" >&2; exit 2 ;;
esac
SEARCHED=
for m in ${METHODS//,/ }; do
  case "$m" in lofar|selfextend|dpe|jetlong|rerope|dca) ;; *) echo "unknown method: $m (see --help)" >&2; exit 2 ;; esac
  if [ -f "configs/tuning/$MODEL/$m.json" ]; then SEARCHED="$SEARCHED $m"; fi
done

ARGS=(--model "$MODEL" --method "$METHODS" --gpus "$GPUS")
if [ -n "$ROOT" ]; then ARGS+=(--root "$ROOT"); fi
if [ "$REPORT" = 1 ]; then
  ARGS+=(--report-only)
elif [ -n "$SEARCHED" ]; then
  if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "OPENAI_API_KEY is not set: the LongMemEval-style answers could not be judged" >&2; exit 1
  fi
  case " $SEARCHED " in *" dpe "*)                                   # DPE candidates with the model's own key-dimension statistics
    if grep -q '"dpe_dims"' "configs/tuning/$MODEL/dpe.json"; then
      MASK=$(python -c "from lofar.paths import DATA; print(DATA)")/dpe/$MODEL/qk_2_norm_selected_dim.pt
      if [ ! -f "$MASK" ]; then
        CUDA_VISIBLE_DEVICES=$(python -c "import sys; from lofar.eval.runner import visible; print(visible(sys.argv[1]))" "${GPUS%%,*}") \
          python tools/dpe_dims.py --model "$MODEL"
      fi
    fi ;;
  esac
fi
python tools/tune.py rounds "${ARGS[@]}"
