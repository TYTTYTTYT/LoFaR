#!/bin/bash
# Build the fused kernels into lofar/kernels/lib/_fused*.so.  The device code (nvcc, C++17) never sees torch headers;
# the bindings (g++, C++20) never see device code.
# The target architecture is the GPU of this machine (H100 / H200: 90a, B200 / GB200: 100a); CUDA_ARCH=90a,100a chooses one or more
# instead, and is needed where no GPU is visible.  sm_100a needs nvcc 12.8 or newer.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}                                    # the Python of the environment (Section 2 of docs/SETUP.md)
mkdir -p "$HERE/lib" "$HERE/build"
CUDA_ARCH=${CUDA_ARCH-} $PY - <<PYE
import os, subprocess, sysconfig, torch
from torch.utils.cpp_extension import include_paths
h = "$HERE"
archs = [a.strip() for a in os.environ.get("CUDA_ARCH", "").split(",") if a.strip()]
if not archs:
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible: set CUDA_ARCH, e.g. CUDA_ARCH=90a (H100 / H200) or CUDA_ARCH=100a (B200 / GB200)")
    major, minor = torch.cuda.get_device_capability()
    archs = [f"{major}{minor}" + ("a" if major >= 9 else "")]   # the architecture-specific target, as the kernels were built and tested
gencode = sum((["-gencode", f"arch=compute_{a},code=sm_{a}"] for a in archs), [])
print("fused kernels for sm_" + ", sm_".join(archs))
so = f"{h}/lib/_fused{sysconfig.get_config_var('EXT_SUFFIX')}"
tmp = f"{h}/build/_fused.so"                      # a running process keeps the old file, a new one gets the whole new file
inc = [f"-I{p}" for p in include_paths(device_type="cuda")] + [f"-I{sysconfig.get_paths()['include']}", f"-I{h}/fused"]
abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"
subprocess.check_call(["nvcc", "-O3", "-std=c++17", "--use_fast_math", "--compiler-options=-fPIC"] + gencode + ["-diag-suppress=20012", f"-I{h}/fused", "-c", f"{h}/fused/fused_launch.cu", "-o", f"{h}/build/fused_launch.o"])
subprocess.check_call(["g++", "-O2", "-std=c++20", "-fPIC", abi, "-DUSE_CUDA", "-Wno-unused-parameter"] + inc + ["-c", f"{h}/fused/fused_ops.cpp", "-o", f"{h}/build/fused_ops.o"])
tl = os.path.join(os.path.dirname(torch.__file__), "lib")
subprocess.check_call(["nvcc", "-shared"] + gencode + [f"{h}/build/fused_launch.o", f"{h}/build/fused_ops.o", "-o", tmp, f"-L{tl}", "-ltorch", "-ltorch_cuda", "-ltorch_cpu", "-lc10", "-lc10_cuda", "-Xlinker", f"-rpath={tl}"])
os.replace(tmp, so)
print("built", so)
PYE
