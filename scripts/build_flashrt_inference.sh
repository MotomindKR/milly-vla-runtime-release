#!/usr/bin/env bash
# Build the pinned Pi0.5 CUDA extensions in the existing SDK inference environment.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
flashrt_root="$repo_root/third_party/FlashRT"
flashrt_python="${FLASHRT_PYTHON:-$repo_root/.venv-inference/bin/python}"
cuda_root="${CUDA_HOME:-/usr/local/cuda-12.8}"
build_jobs="${FLASHRT_BUILD_JOBS:-1}"
gpu_arch="${FLASHRT_GPU_ARCH:-120}"

if pgrep -f '[m]illy-inference-web|[m]illy_vla_runtime\.(inference_app|orange_app)|[m]illy-policy-service|[m]illy-collect-sdk' >/dev/null; then
  echo 'Stop all Milly sessions before building FlashRT.' >&2
  exit 1
fi
test -x "$flashrt_python"
test -x "$cuda_root/bin/nvcc"
test -f "$flashrt_root/CMakeLists.txt"
"$flashrt_python" -c 'import pybind11, torch; print("Building with", torch.__version__)'
if ! test -f "$flashrt_root/third_party/cutlass/include/cutlass/cutlass.h"; then
  git clone --depth 1 --branch v4.4.2 \
    https://github.com/NVIDIA/cutlass.git "$flashrt_root/third_party/cutlass"
fi
cmake -S "$flashrt_root" -B "$flashrt_root/build-inference" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" \
  -DCUDAToolkit_ROOT="$cuda_root" \
  -DPython3_EXECUTABLE="$flashrt_python" \
  -DGPU_ARCH="$gpu_arch" -DFA2_ARCH_NATIVE_ONLY=ON -DFLASHRT_PI05_ONLY=ON
cmake --build "$flashrt_root/build-inference" --parallel "$build_jobs" \
  --target flash_rt_kernels flash_rt_fa2
LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$flashrt_python" -c \
  'from flash_rt import flash_rt_fa2, flash_rt_kernels
from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
print("FlashRT Pi0.5 CUDA extensions and frontend ready")'
