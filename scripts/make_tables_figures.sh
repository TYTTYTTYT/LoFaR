#!/usr/bin/env bash
# Every table and figure of the paper, and the numbers of its text that no table holds, from the results under the results root
# (CPU only).
#
#   bash scripts/make_tables_figures.sh [--tables DIR] [--figs DIR]
#
# Runs, in this order:
#   analysis/paper_tables.py           the main results (long_main, short, short_detail, niah4, passkey, ruler, lme, ib, helmet) and
#                                      three head-analysis tables (headbands_full, lagprofile, sinkshift)
#   tools/static_attn/table.py         the band-intervention tables
#   tools/static_prior/table.py        the table of the fitted and the closed-form distance profile (saf_main)
#   analysis/ablation_tables.py        ablation, calib, slowpos
#   analysis/analysis_tables_extra.py  farnative, sinklevel
#   analysis/analysis_numbers.py       numbers of the analysis text            -> printed, and <tables>/analysis_numbers.txt
#   analysis/experiment_numbers.py     numbers of the experiments text         -> printed, and <tables>/experiment_numbers.txt
#   analysis/fig_paper.py              retrieval_n4, passkey, ppl, retrieval
#   analysis/fig_pareto.py             pareto, pareto_teaser (drawn by LaTeX: no PDF without pdflatex)
#   analysis/crop_figs.py              the white border of every figure PDF cut (skipped without pdfcrop, pdfinfo and pdftoppm)
#
# Results are read from $LOFAR_OUT (default <repo>/outputs).  The tables go to --tables (default $LOFAR_TABLES, else
# <results>/tables), the figures to --figs (default $LOFAR_FIGS, else <results>/figs).  Every generator works from whatever results
# exist and says what is absent ("not found: <path>"); the cells of an absent result are "--".  A generator that fails does not
# stop the others; the script then ends with status 1 and names it.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-python}
while [ $# -gt 0 ]; do
  case "$1" in
    --tables) export LOFAR_TABLES=$2; shift 2 ;;
    --figs) export LOFAR_FIGS=$2; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
OUT=$("$PY" -c "from lofar.paths import OUTPUTS; print(OUTPUTS)")
export LOFAR_TABLES=${LOFAR_TABLES:-$OUT/tables} LOFAR_FIGS=${LOFAR_FIGS:-$OUT/figs}
mkdir -p "$LOFAR_TABLES" "$LOFAR_FIGS"
echo "results: $OUT   tables: $LOFAR_TABLES   figures: $LOFAR_FIGS"

FAILED=()
# run CMD...: one generator; a failure is noted and the script goes on.
run() { echo; echo "== $*"; "$@" || { FAILED+=("$*"); echo "FAILED: $*" >&2; }; }
# numbers FILE CMD...: a generator that prints its numbers, also kept in FILE.
numbers() { local f=$1; shift; echo; echo "== $*"; "$@" | tee "$f" || { FAILED+=("$*"); echo "FAILED: $*" >&2; }; }

run "$PY" analysis/paper_tables.py
run "$PY" tools/static_attn/table.py
run "$PY" tools/static_prior/table.py
run "$PY" analysis/ablation_tables.py
run "$PY" analysis/analysis_tables_extra.py
numbers "$LOFAR_TABLES/analysis_numbers.txt" "$PY" analysis/analysis_numbers.py
numbers "$LOFAR_TABLES/experiment_numbers.txt" "$PY" analysis/experiment_numbers.py
run "$PY" analysis/fig_paper.py
run "$PY" analysis/fig_pareto.py

PDFS=()
for f in retrieval_n4 passkey ppl retrieval pareto pareto_teaser; do
  if [ -f "$LOFAR_FIGS/$f.pdf" ]; then PDFS+=("$LOFAR_FIGS/$f.pdf"); fi
done
if ! { command -v pdfcrop && command -v pdfinfo && command -v pdftoppm; } > /dev/null; then
  echo; echo "figures not cropped: pdfcrop, pdfinfo or pdftoppm not found"
elif [ ${#PDFS[@]} -gt 0 ]; then
  run "$PY" analysis/crop_figs.py "${PDFS[@]}"
fi

echo
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "failed:" >&2; printf '  %s\n' "${FAILED[@]}" >&2; exit 1
fi
echo "tables: $LOFAR_TABLES   figures: $LOFAR_FIGS"
