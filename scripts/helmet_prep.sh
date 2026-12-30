#!/usr/bin/env bash
# Prepare HELMET runs through the engine (no GPU needed; about 1 h, about 60 GB under $LOFAR_DATA/helmet):
#   the packages the official scorers need, nltk punkt_tab, the official HELMET data tarball (princeton-nlp/HELMET on the Hub, 34 GB
#   unpacked), the Hugging Face datasets HELMET loads by name, exported with datasets 3.6 installed in $LOFAR_DATA/helmet/ds3
#   (tools/helmet_export_hf.py: the datasets of the environment refuses loading scripts; nlu_evaluation_data is rebuilt from its
#   source CSV, its Hub copy is not available), the Llama-2 tokenizer HELMET truncates documents with (gated: the Hugging Face token
#   needs Llama-2 access), the T5 NLI model of the ALCE (cite) scorer, and accelerate in $LOFAR_DATA/helmet/pylib (the ALCE scorer
#   loads T5 with device_map="auto"; lofar/eval/helmet.py puts pylib on sys.path, so the environment itself is not changed).
#
#   bash scripts/helmet_prep.sh
#
# Environment: PY, the Python of the environment (default: python); LOFAR_DATA (default: <repo>/lofar_data, as lofar/paths.py).
# Needs third_party/HELMET (scripts/setup_env.sh clones it) and wget.
# Each step is skipped when its marker exists, a failed step stops the script (run it again); prep.ok at the end.
# Log: $LOFAR_DATA/helmet/prep.log
set -euo pipefail
case "${1-}" in
  "") ;;
  -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
esac
PY=$(command -v "${PY:-python}") || { echo "no Python found: activate the environment of scripts/setup_env.sh, or set PY" >&2; exit 1; }
case "$PY" in /*) ;; *) PY=$PWD/$PY ;; esac                       # absolute paths: the steps below run in the data folder
case "${LOFAR_DATA-}" in ""|/*) ;; *) LOFAR_DATA=$PWD/$LOFAR_DATA ;; esac
cd "$(dirname "$0")/.."
R=$PWD
LOFAR_DATA=${LOFAR_DATA:-${LOFAR_WORK:-$R}/lofar_data}
[ -f "${LOFAR_HELMET:-$R/third_party/HELMET}/eval.py" ] \
  || { echo "third_party/HELMET is missing: scripts/setup_env.sh clones HELMET's official code there" >&2; exit 1; }
mkdir -p "$LOFAR_DATA/helmet"
D=$(cd "$LOFAR_DATA/helmet" && pwd)
exec > >(tee -a "$D/prep.log") 2>&1
cd "$D"
"$PY" -m pip install -q --no-deps pytrec_eval-terrier || true      # pip may fail on its summary after installing; the import below is the check
"$PY" -c "import nltk; nltk.download('punkt_tab', quiet=True); import pytrec_eval; print('pip / nltk ok')"
if [ ! -f data.ok ]; then
  wget -q -c https://huggingface.co/datasets/princeton-nlp/HELMET/resolve/main/data.tar.gz
  tar -xzf data.tar.gz
  rm -f data.tar.gz
  touch data.ok
fi
echo "data ok $(du -sh data | cut -f1)"
if [ ! -f export.ok ]; then
  [ -d "$D/ds3/datasets" ] || "$PY" -m pip install -q --target "$D/ds3" "datasets==3.6.0" "huggingface_hub==0.30.2" || true
  PYTHONPATH=$D/ds3 "$PY" "$R/tools/helmet_export_hf.py" --out "$D/hf"
  touch export.ok
fi
if [ ! -f pylib.ok ]; then
  "$PY" -m pip install -q --no-deps --target "$D/pylib" accelerate
  touch pylib.ok
fi
H=$(dirname "$PY")/hf                                              # the Hugging Face CLI of the environment
[ -x "$H" ] || H=hf
"$H" download meta-llama/Llama-2-7b-hf --include "tokenizer*" "*.json" --exclude "*.safetensors" "*.bin" > /dev/null
"$H" download google/t5_xxl_true_nli_mixture > /dev/null
echo "models ok"
touch prep.ok
echo "HELMET prep done: $D"
