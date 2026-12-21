#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ${1:-} == --setup || ${1:-} == --download-only ]]; then
  if [[ $# != 1 ]]; then
    echo "설치와 추론은 별도로 실행하세요. --setup 또는 --download-only만 지정하세요." >&2
    exit 2
  fi
  if [[ $1 == --download-only ]]; then
    exec python3 scripts/fetch_inference_dependencies.py
  fi
  exec bash scripts/setup_orange_inference.sh
fi

python="${MILLY_PYTHON:-$PWD/.venv-inference/bin/python}"
if [[ ! -x "$python" ]]; then
  echo "추론 환경이 없습니다. GUIDE.md를 확인하고 실제 장비에서는 $0 --setup 을 실행하세요." >&2
  exit 1
fi
export PYTHONPATH="$PWD/src:$PWD/third_party/FlashRT"
export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda-12.8}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
exec "$python" -m milly_vla_runtime.orange_app "$@"
