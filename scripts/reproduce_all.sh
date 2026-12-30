#!/usr/bin/env bash
# Every experiment of the paper, one group after the other, then its tables and figures.
#
#   bash scripts/reproduce_all.sh --gpus 0,1,2,3 [--only GROUP[,GROUP...]] [--with-235b]
#
# Groups, run in this order (--only: default all):
#   main       scripts/reproduce_main.sh for every model: the long-context benchmarks, the short tasks, HELMET
#   tuning     scripts/reproduce_tuning.sh for every model: the hyperparameter search on the validation set
#   ablations  scripts/reproduce_ablations.sh
#   analysis   scripts/reproduce_analysis.sh
#   cost       scripts/reproduce_cost.sh
#   tables     scripts/make_tables_figures.sh (CPU): from whatever results are present
#
# --with-235b: also Qwen3-235B-A22B in `main` and `tuning` (four 141 GB GPUs or eight 80 GB GPUs; about 470 GB of weights).
#
# This is weeks of GPU time on four GPUs; each group's script can be run on its own, per model, and every run resumes from its
# result files.  Before: scripts/setup_env.sh --extras, scripts/prepare_data.sh --analysis --helmet (with --models all for
# --with-235b), OPENAI_API_KEY for the GPT-4o judges.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=0
ONLY=main,tuning,ablations,analysis,cost,tables
BIG=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --with-235b) BIG=1; shift ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
for g in ${ONLY//,/ }; do
  case "$g" in main|tuning|ablations|analysis|cost|tables) ;; *) echo "unknown group: $g (see --help)" >&2; exit 2 ;; esac
done
has() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
MODELS="olmo2-7b-instruct llama3-8b-instruct gemma2-9b-it jet-nemotron-4b qwen3-8b"

if has main; then
  bash scripts/reproduce_main.sh --model all --gpus "$GPUS"
  if [ "$BIG" = 1 ]; then bash scripts/reproduce_main.sh --model qwen3-235b-a22b --gpus "$GPUS"; fi
fi
if has tuning; then
  for m in $MODELS; do bash scripts/reproduce_tuning.sh --model "$m" --gpus "$GPUS"; done
  if [ "$BIG" = 1 ]; then bash scripts/reproduce_tuning.sh --model qwen3-235b-a22b --gpus "$GPUS"; fi
fi
if has ablations; then bash scripts/reproduce_ablations.sh --gpus "$GPUS"; fi
if has analysis; then bash scripts/reproduce_analysis.sh --gpus "$GPUS"; fi
if has cost; then bash scripts/reproduce_cost.sh --gpus "$GPUS"; fi
if has tables; then bash scripts/make_tables_figures.sh; fi
echo "all selected groups done"
