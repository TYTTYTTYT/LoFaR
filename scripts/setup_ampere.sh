#!/usr/bin/env bash
# Set up the environment on an Ampere GPU (sm_80): the variant of scripts/setup_env.sh for the architecture whose attention backend
# is FlashAttention-2 with a Triton far-pass kernel (docs/KERNELS.md).  A Python 3.12 venv with the pinned packages, HELMET's
# official code at its pinned commit, FlashAttention 2.8.3 built from its source distribution for sm_80, and the fused kernels.
#
#   bash scripts/setup_ampere.sh [--venv DIR] [--torch-index URL] [--extras]
#
#   --venv DIR          the virtual environment (default: .venv in the repository; created if missing)
#   --torch-index URL   the PyTorch wheel index of your CUDA version (default: https://download.pytorch.org/whl/cu126)
#   --extras            also install the packages of the gated-delta-rule layers (Jet-Nemotron-4B, and the Qwen3.5 analysis),
#                       with causal-conv1d built for sm_80
#
# FlashAttention-2 is compiled with C++20 (the headers of torch 2.14 need it) and with every head dimension (its dispatch
# references all of them); MAX_JOBS bounds the parallel compile jobs.  About an hour, most of it that build.
# Needs: Python 3.12, git, a CUDA toolkit 12.6 or newer with nvcc on the PATH, an Ampere GPU.  Afterwards:
#   source <venv>/bin/activate && export PYTHONPATH=$PWD
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
VENV=$REPO/.venv
TORCH_INDEX=https://download.pytorch.org/whl/cu126
EXTRAS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV=$2; shift 2 ;;
    --torch-index) TORCH_INDEX=$2; shift 2 ;;
    --extras) EXTRAS=1; shift ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
JOBS=${MAX_JOBS:-$(( $(nproc) > 96 ? 96 : $(nproc) ))}

# pinned third-party source, the commit of scripts/setup_env.sh (the FlashAttention fork it also clones is the source of the sm_90
# attention kernels only)
HELMET_URL=https://github.com/princeton-nlp/HELMET.git
HELMET_COMMIT=aeadacc6593e9a222a84b0660b186a4e23d2efda

echo "== Python environment: $VENV"
PYTHON=${PYTHON:-python3.12}
command -v "$PYTHON" >/dev/null || PYTHON=python3
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
VENV=$(cd "$VENV" && pwd)
PY=$VENV/bin/python
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required, found %d.%d" % sys.version_info[:2]'
"$PY" -m pip install -q --upgrade pip wheel setuptools packaging ninja
"$PY" -m pip install -q torch==2.14.0 --index-url "$TORCH_INDEX"
CAP=$("$PY" -c "import torch; print('%d%d' % torch.cuda.get_device_capability() if torch.cuda.is_available() else '')")
case "$CAP" in
  8*) ;;
  "") echo "no GPU visible: this script builds for the Ampere GPU of the machine" >&2; exit 1 ;;
  *) echo "sm_$CAP GPU: this script is for Ampere (sm_8x); use scripts/setup_env.sh" >&2; exit 1 ;;
esac
"$PY" -m pip install -q -r requirements.txt
"$PY" -m nltk.downloader -q punkt punkt_tab          # the sentence splitter of RULER's essay haystack
TMP=$(mktemp -d)                                    # build folder of the source packages
trap 'rm -rf "$TMP"' EXIT
if [ "$EXTRAS" = 1 ]; then
  "$PY" -m pip install -q einops fla-core==0.5.2 flash-linear-attention==0.5.2
  ( cd "$TMP" && MAX_JOBS=$JOBS TORCH_CUDA_ARCH_LIST=8.0 CAUSAL_CONV1D_FORCE_BUILD=TRUE "$PY" -m pip install -q --no-build-isolation causal-conv1d )
fi

clone_at() {   # url, folder, commit: a checkout of exactly that commit
  local url=$1 dir=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then
    git clone -q "$url" "$dir"
  fi
  git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$dir" fetch -q origin "$commit"
  git -C "$dir" checkout -q "$commit"
  echo "   $dir at $(git -C "$dir" rev-parse --short HEAD)"
}
echo "== third-party sources"
mkdir -p third_party
clone_at "$HELMET_URL" third_party/HELMET "$HELMET_COMMIT"

echo "== kernels"
( cd "$TMP" && "$PY" -m pip download -q --no-deps --no-binary :all: --no-build-isolation flash-attn==2.8.3 && tar xzf flash_attn-2.8.3.tar.gz \
  && cd flash_attn-2.8.3 && sed -i "s/-std=c++17/-std=c++20/g" setup.py \
  && MAX_JOBS=$JOBS FLASH_ATTN_CUDA_ARCHS=80 FLASH_ATTENTION_FORCE_BUILD=TRUE NVCC_THREADS=2 "$PY" -m pip install -q --no-build-isolation . )
PY=$PY bash lofar/kernels/build_fused.sh
PYTHONPATH=$REPO "$PY" -c "
from lofar.kernels import BACKENDS; import flash_attn, torch
print('   torch', torch.__version__, 'flash-attn', flash_attn.__version__, 'kernel backends:', BACKENDS)
assert BACKENDS == {'lc': 'cuda', 'attn': 'fa2'}, BACKENDS"
echo "== done.  Next:  source $VENV/bin/activate && export PYTHONPATH=$REPO && bash scripts/prepare_data.sh"
