#!/usr/bin/env bash
# Set up the v2 environment (MMPose InterNet) for GestureCam.
#
# Why not a plain "pip install -r requirements-v2.txt"?
#   MMPose 1.3.x wants the compiled `mmcv` package, and no prebuilt mmcv wheel
#   exists for torch >= 2.6 / CUDA 13. We install `mmcv-lite` (pure Python) and
#   use the shims in twohand/compat.py for the handful of ops MMPose imports.
#
# Existing CUDA-enabled torch in the base interpreter is reused via
# --system-site-packages; otherwise torch is installed into the venv.
set -euo pipefail

PYTHON="${PYTHON:-python3}"

"$PYTHON" -m venv --system-site-packages .venv-mmpose
# shellcheck disable=SC1091
source .venv-mmpose/bin/activate
python -m pip install --upgrade pip

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "[setup-v2] installing CUDA-enabled torch/torchvision"
  pip install torch torchvision
fi

pip install mmengine xtcocotools munkres terminaltables json-tricks "numpy<2" "opencv-python>=4.8,<5" "mediapipe==0.10.35"
pip install --no-deps "mmcv-lite==2.1.0" "mmpose==1.3.2"

python - <<'PY'
import torch
import mmpose
print(f"[setup-v2] torch {torch.__version__} (cuda={torch.cuda.is_available()}) | mmpose {mmpose.__version__}")
PY
echo "[setup-v2] done — run: .venv-mmpose/bin/python main2.py --help"
