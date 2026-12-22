#!/usr/bin/env bash
# Unified one-click deployment script for Huawei Cloud ModelArts (V100-32GB), AutoDL, and Linux GPU servers.
# Usage:
#   bash scripts/setup_cloud.sh
#   WEIGHTS_ARCHIVE=/path/to/syncbreaker_weights.tar.gz bash scripts/setup_cloud.sh   # offline cloud-drive bundle
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
HF_MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"
PIP_INDEX="${PIP_INDEX_URL:-}"
SKIP_WEIGHTS="${SKIP_WEIGHTS:-0}"
WEIGHTS_ARCHIVE="${WEIGHTS_ARCHIVE:-}"
REQUIRE_GPU="${REQUIRE_GPU:-1}"

echo "=== [1/6] Checking system tools & GPU ==="
for cmd in git ffmpeg curl; do
  command -v "$cmd" >/dev/null || { echo "[ERROR] Missing required command: $cmd"; exit 1; }
done
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
elif [ "$REQUIRE_GPU" = "1" ]; then
  echo "[ERROR] nvidia-smi not found. Launch this script on a CUDA GPU instance (set REQUIRE_GPU=0 to bypass)."
  exit 1
fi

echo "=== [2/6] Installing Python dependencies (preserving preinstalled CUDA PyTorch) ==="
PIP_ARGS=()
[ -n "$PIP_INDEX" ] && PIP_ARGS+=(-i "$PIP_INDEX")
if "$PYTHON_BIN" -c 'import torch, torchvision, torchaudio; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  echo "  Detected working CUDA PyTorch in container; keeping host torch/torchvision/torchaudio."
  grep -Ev '^(#|\s*$|torch(vision|audio)?([<>=!~]|$))' requirements.txt > /tmp/syncbreaker_reqs_notorch.txt
  "$PYTHON_BIN" -m pip install "${PIP_ARGS[@]}" -r /tmp/syncbreaker_reqs_notorch.txt
  rm -f /tmp/syncbreaker_reqs_notorch.txt
else
  "$PYTHON_BIN" -m pip install "${PIP_ARGS[@]}" -r requirements.txt
fi

echo "=== [3/6] Cloning & patching upstream vendor libraries ==="
mkdir -p vendor
if [ ! -d vendor/hallo/.git ]; then
  git clone https://github.com/fudan-generative-vision/hallo.git vendor/hallo
fi
git -C vendor/hallo checkout 8fd7c572a3d43c2a9c1a5473219ce4fc1b6e3ed2
if ! git -C vendor/hallo apply --reverse --check ../../patches/xformers-import.patch >/dev/null 2>&1; then
  git -C vendor/hallo apply ../../patches/xformers-import.patch
fi
if [ ! -d vendor/syncnet_python/.git ]; then
  git clone https://github.com/joonson/syncnet_python.git vendor/syncnet_python
fi

echo "=== [4/6] Preparing pretrained & scoring weights (~11.3 GB) ==="
mkdir -p assets/pretrained_models assets/metrics .cache/torch/hub/checkpoints
if [ -n "$WEIGHTS_ARCHIVE" ]; then
  echo "  Extracting offline weights archive: $WEIGHTS_ARCHIVE"
  case "$WEIGHTS_ARCHIVE" in
    *.tar.gz|*.tgz|*.tar) tar -xf "$WEIGHTS_ARCHIVE" -C "$ROOT" ;;
    *.zip) "$PYTHON_BIN" -m zipfile -e "$WEIGHTS_ARCHIVE" "$ROOT" ;;
    *) echo "[ERROR] Unsupported archive format: $WEIGHTS_ARCHIVE"; exit 1 ;;
  esac
elif [ "$SKIP_WEIGHTS" != "1" ]; then
  HF_ENDPOINT="$HF_MIRROR" "$PYTHON_BIN" -c '
from huggingface_hub import snapshot_download
snapshot_download("fudan-generative-ai/hallo", local_dir="assets/pretrained_models")
'
  if [ ! -s assets/metrics/syncnet_v2.model ]; then
    (cd vendor/syncnet_python && bash download_model.sh)
    cp -f vendor/syncnet_python/data/syncnet_v2.model assets/metrics/syncnet_v2.model.tmp
    mv -f assets/metrics/syncnet_v2.model.tmp assets/metrics/syncnet_v2.model
  fi
  S3FD_DST=".cache/torch/hub/checkpoints/s3fd-619a316812.pth"
  if [ ! -s "$S3FD_DST" ]; then
    echo "  Caching S3FD face detector for offline SyncNet scoring..."
    curl -fL "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth" -o "${S3FD_DST}.tmp"
    mv -f "${S3FD_DST}.tmp" "$S3FD_DST"
  fi
else
  echo "  SKIP_WEIGHTS=1 set; expecting weights already placed under assets/ and .cache/."
fi

echo "=== [5/6] Linking Hallo pretrained_models & verifying key checkpoints ==="
HALLO_LINK="$ROOT/vendor/hallo/pretrained_models"
if [ -d "$HALLO_LINK" ] && [ ! -L "$HALLO_LINK" ]; then
  echo "[ERROR] $HALLO_LINK already exists as a real directory; remove or move it before symlinking."
  exit 1
fi
ln -sfn "$ROOT/assets/pretrained_models" "$HALLO_LINK"
for req_file in \
  "$HALLO_LINK/hallo/net.pth" \
  "$HALLO_LINK/audio_separator/Kim_Vocal_2.onnx" \
  "$ROOT/assets/metrics/syncnet_v2.model" \
  "$ROOT/.cache/torch/hub/checkpoints/s3fd-619a316812.pth"; do
  [ -s "$req_file" ] || { echo "[ERROR] Required weight missing or empty: $req_file"; exit 1; }
done

echo "=== [6/6] Running strict GPU, import & activation-checkpointing self-check ==="
REQUIRE_GPU="$REQUIRE_GPU" PYTHONPATH="$ROOT:$ROOT/vendor/hallo:$ROOT/vendor/syncnet_python" "$PYTHON_BIN" - <<'PY'
import os, torch, diffusers, transformers, soundfile, pesq, av, decord, moviepy.editor
import hallo, SyncNetModel, syncbreaker
from syncbreaker import huawei_memory
if os.environ.get("REQUIRE_GPU", "1") == "1" and not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() is False on GPU deployment")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / (1024**3)
    print(f"READY: torch={torch.__version__} | GPU={props.name} ({gb:.1f} GiB) | auto_v100_ckpt={gb <= 36.0}")
else:
    print(f"READY (CPU-only override): torch={torch.__version__}")
PY

echo ""
echo "Deployment ready! Choose your cloud access mode:"
echo "  [Huawei Cloud ModelArts] $PYTHON_BIN frontend/serve_preview.py --host 127.0.0.1 --port 8024"
echo "    -> Laptop SSH tunnel:  ssh -N -L 8024:127.0.0.1:8024 -p <port> ma-user@<host>"
echo "  [AutoDL Custom Service]  $PYTHON_BIN frontend/serve_preview.py --host 0.0.0.0 --port 6006 --allow-remote"
echo "    -> Open the AutoDL Console '自定义服务' URL directly in your browser (no SSH tunnel needed)."
