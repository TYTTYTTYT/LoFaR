#!/usr/bin/env bash
# The ablation and diagnostic experiments, then their tables.
#
#   bash scripts/reproduce_ablations.sh [--gpus 0,1,2,3] [--only PART[,PART...]] [--model NAME]
#
# Parts, run in this order (--only: default all):
#   ablation    one part of LoFaR changed at a time, and ReRoPE without its far high- and mid-frequency planes: the "validation" variants
#               of configs/ablation/<model>.json that the table reads, on the small validation set (data/tuning/val_mini.json, 270
#               prompts of 128k) through tools/tune.py run.  Qwen3-8B and Llama-3-8B-Instruct.              -> ablation.tex
#   calib       the three calibrations at c = 1, 2, 3 and none, same set, same models (variants shared with
#               `ablation` run once).                                                                        -> calib.tex
#   slowpos     tools/band_pin.py: the far low-frequency planes at five distances (the "slowpos" variants): its check, perplexity on 16
#               held-out PG-19 windows of 128k, passkey at 128k and 256k.  One GPU per model.                -> slowpos.tex
#   farnative   tools/band_drop.py: Qwen3-4B-Instruct-2507 unmodified, without its far high-frequency planes and without its far high-
#               and mid-frequency planes, on LongMemEval, RULER 128k, LongBench v1 / v2 and InfiniteBench; then the official
#               LongMemEval judge (tools/lme_rejudge.py).                                                    -> farnative.tex
#   sinklevel   tools/sink_ref_diag.py: the sink against the best far key on a 128k PG-19 prompt, Llama-3-8B-Instruct, Qwen3-8B and
#               OLMo-2-7B-Instruct at their recent field and first low-frequency plane.  One GPU per model.  -> sinklevel.tex
#   short       tools/short_cells.py: passkey and 4-needle cells at or below the training window (Qwen3-8B, Llama-3-8B-Instruct), which
#               the passkey and 4-needle tables and figures of the main results read; no table of its own.
#
# --model NAME: only the runs of this model (qwen3-8b, llama3-8b-instruct, olmo2-7b-instruct, qwen3-4b-instruct); the tables are
# written from whatever results exist, with "--" where one is missing.
#
# Before: scripts/setup_env.sh and scripts/prepare_data.sh --analysis (--analysis: the weights of Qwen3-4B-Instruct-2507, for
# farnative); OPENAI_API_KEY for ablation, calib and farnative (the GPT-4o judge of the LongMemEval answers).  Results go to
# $LOFAR_OUT (default <repo>/outputs), the tables to $LOFAR_TABLES (default <results>/tables).  The runs resume from their result
# files (a sink-level run, one prefill, starts over), so an interrupted run is started again with the same command.
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=0; ONLY=ablation,calib,slowpos,farnative,sinklevel,short; MODEL=
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
for part in ${ONLY//,/ }; do
  case "$part" in ablation|calib|slowpos|farnative|sinklevel|short) ;; *) echo "unknown part: $part (see --help)" >&2; exit 2 ;; esac
done
case "$MODEL" in
  ""|qwen3-8b|llama3-8b-instruct|olmo2-7b-instruct|qwen3-4b-instruct) ;;
  *) echo "no run of this script uses the model $MODEL (see --help)" >&2; exit 2 ;;
esac

# has PART: the part is selected.  models NAME...: those of a part's models that run.  join: wait for the background jobs, 1 if one failed.
has() { case ",$ONLY," in *",$1,"*) return 0 ;; esac; return 1; }
models() { local m; for m in "$@"; do if [ -z "$MODEL" ] || [ "$MODEL" = "$m" ]; then echo "$m"; fi; done; }
PIDS=()
join() { local rc=0 p; for p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p" || rc=1; done; PIDS=(); return $rc; }
IFS=, read -ra GPU <<< "$GPUS"
OUT=$(python -c "from lofar.paths import OUTPUTS; print(OUTPUTS)")
if { has ablation || has calib || has farnative; } && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "OPENAI_API_KEY is not set: the LongMemEval answers of ablation, calib and farnative could not be judged" >&2; exit 1
fi

TABLES=                                                                            # of ablation,calib,slowpos: the selected ones
for t in ablation calib slowpos; do if has $t; then TABLES=${TABLES:+$TABLES,}$t; fi; done
VAL=${TABLES%slowpos}; VAL=${VAL%,}                                                # the tables of the validation runs among them
if [ -n "$TABLES" ] && [ -n "$(models qwen3-8b llama3-8b-instruct)" ]; then         # the tags of configs/ablation against the code
  python analysis/ablation_tables.py --check $(models qwen3-8b llama3-8b-instruct)
fi

if [ -n "$VAL" ]; then
  for m in $(models qwen3-8b llama3-8b-instruct); do
    for method in lofar rerope; do
      GRID=$(python analysis/ablation_tables.py --grid "$m" "$method" --only "$VAL")
      if [ "$GRID" != "[]" ]; then
        python tools/tune.py run --model "$m" --method "$method" --root "$OUT/tune/ablation/$m" --samples data/tuning/val_mini.json \
          --grid "$GRID" --gpus "$GPUS"
      fi
    done
  done
fi

if has slowpos; then
  k=0
  for m in $(models llama3-8b-instruct qwen3-8b); do
    g=${GPU[$((k % ${#GPU[@]}))]}
    ( python tools/band_pin.py check --model "$m" --gpus "$g" && python tools/band_pin.py run --model "$m" --gpus "$g" \
      && python tools/band_pin.py passkey --model "$m" --gpus "$g" ) &
    PIDS+=($!); k=$((k + 1))
    if [ $((k % ${#GPU[@]})) -eq 0 ]; then join; fi                                # every GPU has a job: wait for them
  done
  join
fi

if has farnative && [ -n "$(models qwen3-4b-instruct)" ]; then
  python tools/band_drop.py --model qwen3-4b-instruct --lc 4096 --only lme,ruler,lbv1,lbv2,ib --gpus "$GPUS"
  L=$OUT/lme_qwen34binstruct
  python tools/lme_rejudge.py "$L/plain" "$L/lc4096f16ftlognpx0" "$L/lc4096f32ftlognpx0"
fi

if has sinklevel; then
  k=0
  for row in "llama3-8b-instruct 1024 32" "qwen3-8b 4096 36" "olmo2-7b-instruct 768 32"; do      # model, recent field, first low-frequency plane
    read -r m lc cf <<< "$row"
    if [ -z "$(models "$m")" ]; then continue; fi
    CUDA_VISIBLE_DEVICES=${GPU[$((k % ${#GPU[@]}))]} python tools/sink_ref_diag.py --model "$m" --Lc "$lc" --cf "$cf" &
    PIDS+=($!); k=$((k + 1))
    if [ $((k % ${#GPU[@]})) -eq 0 ]; then join; fi
  done
  join
fi

if has short; then
  for m in $(models qwen3-8b llama3-8b-instruct); do
    python tools/short_cells.py --model "$m" --gpus "$GPUS"
  done
fi

if [ -n "$TABLES" ]; then python analysis/ablation_tables.py --only "$TABLES"; fi
if has farnative || has sinklevel; then python analysis/analysis_tables_extra.py; fi
