#!/usr/bin/env bash
# Set up the environment: a Python 3.12 venv with the pinned packages, the two third-party repositories at their pinned commits
# (the FlashAttention fork the attention kernels are built from, and HELMET's official code), and the compiled kernels.
#
#   bash scripts/setup_env.sh [--venv DIR] [--torch-index URL] [--extras] [--no-kernels]
#
#   --venv DIR          the virtual environment (default: .venv in the repository; created if missing)
#   --torch-index URL   the PyTorch wheel index of your CUDA version (default: https://download.pytorch.org/whl/cu126)
#   --extras            also install the packages of the gated-delta-rule layers (Jet-Nemotron-4B, and the Qwen3.5 analysis)
#   --no-kernels        skip the kernel builds (a machine without nvcc or without a GPU: data preparation and the table
#                       generators still work; the engine then runs its PyTorch fall-back kernels)
#
# Needs: Python 3.12, git, a CUDA toolkit 12.6 or newer with nvcc on the PATH (for the kernels).  Afterwards:
#   source <venv>/bin/activate && export PYTHONPATH=$PWD
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
VENV=$REPO/.venv
TORCH_INDEX=https://download.pytorch.org/whl/cu126
EXTRAS=0
KERNELS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV=$2; shift 2 ;;
    --torch-index) TORCH_INDEX=$2; shift 2 ;;
    --extras) EXTRAS=1; shift ;;
    --no-kernels) KERNELS=0; shift ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done

# pinned third-party sources
ATTN_URL=https://github.com/TYTTYTTYT/infrope_attn.git
ATTN_COMMIT=6fd43a5121b6085a3b6a5426cf3d4cde027192df
HELMET_URL=https://github.com/princeton-nlp/HELMET.git
HELMET_COMMIT=aeadacc6593e9a222a84b0660b186a4e23d2efda

echo "== Python environment: $VENV"
PYTHON=${PYTHON:-python3.12}
command -v "$PYTHON" >/dev/null || PYTHON=python3
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
PY=$VENV/bin/python
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required, found %d.%d" % sys.version_info[:2]'
"$PY" -m pip install -q --upgrade pip wheel setuptools packaging ninja
"$PY" -m pip install -q torch==2.14.0 --index-url "$TORCH_INDEX"
"$PY" -m pip install -q -r requirements.txt
"$PY" -m nltk.downloader -q punkt punkt_tab          # the sentence splitter of RULER's essay haystack
if [ "$EXTRAS" = 1 ]; then
  "$PY" -m pip install -q einops fla-core==0.5.2 flash-linear-attention==0.5.2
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
clone_at "$ATTN_URL" third_party/infrope_attn "$ATTN_COMMIT"
git -C third_party/infrope_attn submodule update -q --init csrc/cutlass
clone_at "$HELMET_URL" third_party/HELMET "$HELMET_COMMIT"

if [ "$KERNELS" = 1 ]; then
  echo "== kernels"
  CAP=$("$PY" -c "import torch; print('%d%d' % torch.cuda.get_device_capability() if torch.cuda.is_available() else '')")
  if [ -z "$CAP" ]; then
    echo "   no GPU visible: kernels not built (build on the GPU machine, or set CUDA_ARCH and run lofar/kernels/build_fused.sh)"
  else
    PY=$PY bash lofar/kernels/build_fused.sh
    if [ "$CAP" = 90 ]; then
      PY=$PY bash lofar/kernels/build_fa3.sh
    elif [ "$CAP" = 80 ]; then
      echo "   sm_80 GPU: the attention backend is FlashAttention-2; build it with scripts/setup_ampere.sh (docs/KERNELS.md)"
    else
      echo "   sm_$CAP GPU: no FlashAttention-3 build for it; see docs/KERNELS.md for the backend of this architecture"
    fi
  fi
  PYTHONPATH=$REPO "$PY" -c "from lofar.kernels import BACKENDS; print('   kernel backends:', BACKENDS)"
fi
echo "== done.  Next:  source $VENV/bin/activate && export PYTHONPATH=$REPO && bash scripts/prepare_data.sh"
