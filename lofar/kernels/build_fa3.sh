#!/bin/bash
# Build the FlashAttention-3 fork (the checkout third_party/infrope_attn that scripts/setup_env.sh makes) as module lc_fa3 (ops under
# torch.ops.lc_fa3) into lofar/kernels/lib.  Forward only, bf16, head dims 128 and 256, the 64 x 128 and 64 x 256 far kernels, the score soft cap, SM90,
# split-KV and varlen.  Rebuild after changing or updating the checkout; docs/KERNELS.md describes the fork.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FORK="$HERE/../../third_party/infrope_attn"
PY=${PY:-python}                                    # the Python of the environment (Section 2 of docs/SETUP.md)
[ -d "$FORK/hopper" ] && [ -e "$FORK/csrc/cutlass/include" ] || { echo "third_party/infrope_attn is missing: run scripts/setup_env.sh" >&2; exit 1; }
SRC=$(cd "$FORK/hopper" && pwd)
if [ -z "${FORCE_FA3-}" ]; then                     # FlashAttention-3 runs on Hopper only; FORCE_FA3=1 builds for another machine anyway
  CAP=$("$PY" -c "import torch; print('%d%d' % torch.cuda.get_device_capability() if torch.cuda.is_available() else '')" 2>/dev/null || true)
  if [ -n "$CAP" ] && [ "$CAP" != "90" ]; then
    echo "FlashAttention-3 runs on Hopper (sm_90) only, this GPU is sm_$CAP; Blackwell needs the FA4 backend (docs/KERNELS.md Section 7)." >&2
    exit 1
  fi
fi
cd "$SRC"
export MAX_JOBS=${MAX_JOBS:-8} NVCC_THREADS=${NVCC_THREADS:-2} FLASH_ATTENTION_FORCE_BUILD=TRUE
# Head dim 256, the 64 x 256 far kernel and the score soft cap are built for Gemma 2; FA3_SLIM=1 builds without them
# (head dim 128 only, no soft cap), which is faster to compile and enough for Qwen3, Llama-3 and OLMo-2.
OFF="BACKWARD FP8 FP16 HDIM96 HDIM192 HDIMDIFF192 SM80 PAGEDKV APPENDKV CLUSTER"
[ -n "${FA3_SLIM-}" ] && OFF="$OFF HDIM256 HDIMDIFF64 SOFTCAP"
for f in $OFF ${DISABLE_EXTRA-}; do
  export FLASH_ATTENTION_DISABLE_$f=TRUE
done
echo "== build start $(date +%T) from $SRC ($(git -C "$SRC" rev-parse --short HEAD)$(git -C "$SRC" diff --quiet HEAD || echo ', with local changes'))"
"$PY" setup.py build_ext --build-lib "$HERE/build/fa3_lib" 2>&1 | grep -vE "^ptxas info|bytes stack frame|^$" | tail -n 8
mkdir -p "$HERE/lib/lc_fa3"                         # a running process keeps the old file, a new one gets the whole new file
for f in "$HERE/build/fa3_lib/lc_fa3/"*; do cp "$f" "$HERE/lib/lc_fa3/.new"; mv "$HERE/lib/lc_fa3/.new" "$HERE/lib/lc_fa3/$(basename "$f")"; done
echo "== build end $(date +%T)"
"$PY" -c "import sys; sys.path.insert(0, '$HERE/lib'); import torch, lc_fa3._C; print('lc_fa3 OK', torch.ops.lc_fa3.fwd)"
