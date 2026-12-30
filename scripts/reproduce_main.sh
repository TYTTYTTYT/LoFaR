#!/usr/bin/env bash
# Run the main evaluation of the paper for one model: every method (LoFaR and the seven baselines) at its setting of the paper
# (lofar/settings.py) on every benchmark of the long-context table, then the official LongMemEval judge and HELMET.
#
#   bash scripts/reproduce_main.sh --model MODEL --gpus 0,1,2,3 [--steps suite,judge,helmet] [--only PREFIXES] [--helmet-first N]
#
#   --model MODEL     olmo2-7b-instruct | llama3-8b-instruct | gemma2-9b-it | jet-nemotron-4b | qwen3-8b | qwen3-235b-a22b,
#                     llama3.1-8b-instruct (the native 128k reference row), or
#                     all = the five single-node models and the reference row, one after the other
#   --gpus LIST       GPU ids; the jobs of a model are spread over them (one job per GPU, or a group of GPUs where a prompt
#                     needs it).  Qwen3-235B-A22B needs four 141 GiB GPUs or eight 80 GiB GPUs.
#   --steps LIST      suite   the benchmark matrix: perplexity to 1M tokens (to 4M for LoFaR and ReRoPE on four models), the passkey
#                             sweep, the five short tasks, LongMemEval, RULER 128k, LongBench v1 / v2, InfiniteBench, 4-needle
#                             retrieval to 1M
#                     judge   LongMemEval answers judged with the official per-type prompts (GPT-4o; needs OPENAI_API_KEY)
#                     helmet  HELMET at 128k for the eight methods, its GPT-4o judges, and the category table
#                     default: all three, in this order
#   --only PREFIXES   suite step only: comma list of job-label prefixes, e.g. ruler/,lme/lofar   (labels are <job>/<method>)
#   --helmet-first N  HELMET on the first N test items of every dataset; default: all items, and 40 for qwen3-235b-a22b
#
# Before: scripts/setup_env.sh and scripts/prepare_data.sh (with --helmet for the helmet step, --analysis for the reference
# row).  Every step resumes from its result files, so an interrupted run is started again with the same command.
# Results: $LOFAR_OUT (default <repo>/outputs); scripts/make_tables_figures.sh turns them into the paper's tables and figures.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH} TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
OUT=${LOFAR_OUT:-$PWD/outputs}
MODEL=""
GPUS=0
STEPS=suite,judge,helmet
ONLY=""
FIRST=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --helmet-first) FIRST=$2; shift 2 ;;
    -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] || { echo "--model is required (see --help)" >&2; exit 2; }
has() { case ",$STEPS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

PAPER_MODELS="olmo2-7b-instruct llama3-8b-instruct gemma2-9b-it jet-nemotron-4b qwen3-8b"
REFERENCE=llama3.1-8b-instruct
COLUMNS="lofar yarn ntk se dpe jl rerope dca"
# the jobs of the paper (the suite also knows the 2M stream and the 4M stream of DCA and Jet-Long, which the paper does not report)
JOBS=nll/,sweep/,mmlu/,gsm8k/,math500/,humaneval/,mmlu_pro/,lme/,ruler/,lbv1/,lbv2/,ib/,niah4/,niah4_hint/,niah4_long/,niah4_hint_long/
JOBS_BASE=nll/,sweep/,lme/,ruler/,lbv1/,lbv2/,ib/,niah4/,niah4_hint/,niah4_long/,niah4_hint_long/      # a base model: no short tasks
JOBS_4M=nll4m/lofar,nll4m/rerope                 # perplexity along 4M tokens, on the models of PPL_4M
PPL_4M="olmo2-7b-instruct llama3-8b-instruct qwen3-8b qwen3-235b-a22b"

suite() {
  local m=$1 only=$ONLY
  if [ -z "$only" ]; then
    only=$JOBS
    [ "$m" = jet-nemotron-4b ] && only=$JOBS_BASE
    case " $PPL_4M " in *" $m "*) only=$only,$JOBS_4M ;; esac
  fi
  "$PY" -m lofar.cli suite --model "$m" --gpus "$GPUS" --only "$only"
}

reference() {   # Llama-3.1-8B-Instruct inside its native 128k window, on the long-context benchmarks
  local g=${GPUS%%,*}
  run() { "$PY" -m lofar.cli run --model "$REFERENCE" --method plain --bench "$1" --bench-opts "$2" --gpus "$g"; }
  run lme '{}'
  run ruler '{"length": 131072}'
  run lbv1 '{}'
  run lbv2 '{"trunc": 120000}'
  run ib '{"trunc": 127000, "per_task": 100}'
}

judge() {
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "the judge step needs OPENAI_API_KEY" >&2; exit 1; }
  "$PY" tools/lme_rejudge.py --paper --model "$1"
}

helmet() {
  local m=$1 first=$FIRST part="" dir table
  [ -z "$first" ] && [ "$m" = qwen3-235b-a22b ] && first=40
  [ "$first" = 0 ] && first=""
  [ -n "$first" ] && part=_first$first
  dir=$OUT/helmet$part/$m
  table=$OUT/helmet/${m}${part}_table.json
  for col in $COLUMNS; do
    "$PY" -m lofar.eval.helmet --model "$m" --col "$col" --gpus "$GPUS" ${first:+--first "$first"}
  done
  if [ -n "${OPENAI_API_KEY:-}" ]; then
    "$PY" tools/helmet_judge.py "$dir"
  else
    echo "OPENAI_API_KEY not set: HELMET's LongQA and Summ are left unjudged, their table cells stay empty" >&2
  fi
  mkdir -p "$OUT/helmet"
  if [ "$m" = jet-nemotron-4b ]; then
    "$PY" tools/helmet_table.py "$dir" --base --json "$table"
  else
    "$PY" tools/helmet_table.py "$dir" --json "$table"
  fi
}

one() {
  local m=$1
  echo "== $m"
  if [ "$m" = "$REFERENCE" ]; then
    if has suite; then reference; fi
    if has judge; then judge "$m"; fi
    return
  fi
  if has suite; then suite "$m"; fi
  if has judge; then judge "$m"; fi
  if has helmet; then helmet "$m"; fi
}

if [ "$MODEL" = all ]; then
  for m in $PAPER_MODELS $REFERENCE; do one "$m"; done
else
  one "$MODEL"
fi
echo "main evaluation done: results under $OUT"
