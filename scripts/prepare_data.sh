#!/usr/bin/env bash
# Download and build everything the experiments read: model weights, benchmark datasets, RULER prompts, PG-19 streams, the
# validation set, DPE's masks; then check every file against data/checksums.json.  Every step is skipped when its files are
# present and correct, so the script can be run again at any time.
#
#   bash scripts/prepare_data.sh [--models LIST|all] [--analysis] [--helmet]
#
#   --models LIST   comma list of registry names (lofar/model/registry.py).  Default: the paper's models that run on one node:
#                   olmo2-7b-instruct,llama3-8b-instruct,gemma2-9b-it,jet-nemotron-4b,qwen3-8b.  "all" adds qwen3-235b-a22b
#                   (about 470 GB of weights).
#   --analysis      also the models and data of the analysis experiments: llama3.1-8b-instruct (the reference row and the
#                   DuoAttention check), qwen3-4b and qwen3-4b-instruct (head analysis, far-band test), DuoAttention's haystack
#   --helmet        also HELMET's data and scorers (scripts/helmet_prep.sh: about 60 GB under $LOFAR_DATA/helmet)
#
# Needs a Hugging Face login (hf auth login, or HF_TOKEN) with access to the gated models: meta-llama/Meta-Llama-3-8B-Instruct,
# google/gemma-2-9b-it and google/gemma-2-2b-it; with --analysis meta-llama/Llama-3.1-8B-Instruct; with --helmet
# meta-llama/Llama-2-7b-hf (tokenizer only).  Data goes to $LOFAR_DATA (default <repo>/lofar_data), models and Hugging Face
# datasets to the Hugging Face cache (HF_HUB_CACHE).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-python}
MODELS=""
ANALYSIS=0
HELMET=0
while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS=$2; shift 2 ;;
    --analysis) ANALYSIS=1; shift ;;
    --helmet) HELMET=1; shift ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
DEFAULT=olmo2-7b-instruct,llama3-8b-instruct,gemma2-9b-it,jet-nemotron-4b,qwen3-8b
[ -z "$MODELS" ] && MODELS=$DEFAULT
[ "$MODELS" = all ] && MODELS=$DEFAULT,qwen3-235b-a22b

"$PY" -m lofar.data prepare --models "$MODELS"
if [ "$ANALYSIS" = 1 ]; then
  "$PY" -m lofar.data prepare --only models,heads --models llama3.1-8b-instruct,qwen3-4b,qwen3-4b-instruct
fi
"$PY" -m lofar.data verify
if [ "$HELMET" = 1 ]; then
  PY=$(command -v "$PY") bash scripts/helmet_prep.sh
fi
echo "data ready"
