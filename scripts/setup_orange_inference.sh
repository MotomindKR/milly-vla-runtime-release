#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
if [[ $(uname -sm) != 'Linux x86_64' || ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "실물 추론 설치에는 Ubuntu x86_64와 CUDA Toolkit 12.8이 필요합니다. GUIDE.md 3단계를 확인하세요." >&2
  exit 1
fi
for tool in git python3 uv ninja nvidia-smi; do
  if ! command -v "$tool" >/dev/null; then
    echo "$tool 명령을 찾지 못했습니다. GUIDE.md의 설치 단계를 확인하세요." >&2
    exit 1
  fi
done
if pgrep -f '[m]illy_vla_runtime\.(inference_app|orange_app)|[m]illy-inference-web|[m]illy-policy-service|[m]illy-collect-sdk' >/dev/null; then
  echo "먼저 실행 중인 Milly 프로그램을 종료하세요." >&2
  exit 1
fi

nvidia-smi --query-gpu=name --format=csv,noheader
python3 scripts/fetch_inference_dependencies.py
python="$PWD/.venv-inference/bin/python"
if [[ ! -x "$python" ]]; then
  uv venv --python 3.12 .venv-inference
fi
export PATH="$PWD/.venv-inference/bin:$PATH"
sdk="$PWD/third_party/motomind_milly_sdk_release"
uv pip install --python "$python" --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.1 torchvision==0.22.1
uv pip install --python "$python" -r requirements-inference.txt \
  "$sdk"/dist/teaching/motomind_teaching_sdk-*.whl "$sdk"/dist/linux_x86_64/motomind_milly_sdk-*.whl
uv pip install --python "$python" --no-deps --no-build-isolation -e third_party/FlashRT
PYTHONPATH="$PWD/src" "$python" -c '
from pathlib import Path
import sys
import torch
from milly_vla_runtime.sdk_follower import verify_release
verify_release(Path(sys.argv[1]))
print(torch.cuda.get_device_name(0), torch.version.cuda)
' "$sdk"
export FLASHRT_PYTHON="$python"
exec bash scripts/build_flashrt_inference.sh
