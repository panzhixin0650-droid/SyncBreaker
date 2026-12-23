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

echo "=== [2/6] Installing Python dependencies (preserving preinstalled CUDA PyTorch >= 2.1) ==="
PIP_ARGS=()
[ -n "$PIP_INDEX" ] && PIP_ARGS+=(-i "$PIP_INDEX")
TMP_CONSTRAINTS="$(mktemp /tmp/syncbreaker_torch_constraints.XXXXXX.txt)"
TMP_REQS="$(mktemp /tmp/syncbreaker_reqs_notorch.XXXXXX.txt)"
trap 'rm -f "$TMP_CONSTRAINTS" "$TMP_REQS"' EXIT
if "$PYTHON_BIN" -c 'import torch, torchvision, torchaudio; v=tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); assert v >= (2, 1) and torch.cuda.is_available(); (torch.randn(8, 8, device="cuda") @ torch.randn(8, 8, device="cuda")).sum().item()' >/dev/null 2>&1; then
  echo "  Detected working CUDA PyTorch >= 2.1 in container; locking host torch/torchvision/torchaudio."
  "$PYTHON_BIN" - <<'PY' > "$TMP_CONSTRAINTS"
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
  grep -Ev '^(#|\s*$|torch(vision|audio)?([<>=!~]|$))' requirements.txt > "$TMP_REQS"
  "$PYTHON_BIN" -m pip install "${PIP_ARGS[@]}" -c "$TMP_CONSTRAINTS" -r "$TMP_REQS"
else
  "$PYTHON_BIN" -m pip install "${PIP_ARGS[@]}" -r requirements.txt
fi
if "$PYTHON_BIN" -c 'import importlib.metadata as md; md.version("onnxruntime"); md.version("onnxruntime-gpu")' >/dev/null 2>&1; then
  echo "  Removing CPU onnxruntime that shadowed onnxruntime-gpu..."
  "$PYTHON_BIN" -m pip uninstall -y onnxruntime >/dev/null 2>&1 || true
  "$PYTHON_BIN" -m pip install --force-reinstall --no-deps "${PIP_ARGS[@]}" onnxruntime-gpu==1.18.0
fi
if ! "$PYTHON_BIN" -c 'import _cffi_backend' >/dev/null 2>&1; then
  echo "  Repairing container cffi C-extension (_cffi_backend)..."
  "$PYTHON_BIN" -m pip install --force-reinstall --no-deps "${PIP_ARGS[@]}" cffi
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

SYNCNET_SHA="961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"
S3FD_SHA="619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"
FAN2D_SHA="cd938726adb1f15f361263cce2db9cb820c42585fa8796ec72ce19107f369a46"
file_sha256() {
  "$PYTHON_BIN" -c 'import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda:f.read(1<<20),b"")]; print(h.hexdigest())' "$1"
}
download_verified() {
  local dst="$1" expected_sha="$2"
  shift 2
  if [ "${FORCE_WEIGHTS:-0}" != "1" ] && [ -s "$dst" ]; then
    if [ "$(file_sha256 "$dst")" = "$expected_sha" ]; then
      return 0
    fi
    echo "  [WARN] Existing $(basename "$dst") failed SHA-256 check; re-downloading..."
    rm -f "$dst"
  fi
  for url in "$@"; do
    echo "  Fetching $(basename "$dst") from $url ..."
    if curl -fL --retry 2 --connect-timeout 15 --max-time 600 "$url" -o "${dst}.tmp"; then
      local got_sha
      got_sha="$(file_sha256 "${dst}.tmp")"
      if [ "$got_sha" = "$expected_sha" ]; then
        mv -f "${dst}.tmp" "$dst"
        return 0
      fi
      echo "  [WARN] SHA-256 mismatch ($got_sha != $expected_sha), trying next mirror..."
    fi
    rm -f "${dst}.tmp"
  done
  echo "[ERROR] Failed to download verified $(basename "$dst")"
  return 1
}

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
  if [ "${FORCE_WEIGHTS:-0}" = "1" ] \
    || [ ! -s assets/pretrained_models/hallo/net.pth ] \
    || [ ! -s assets/pretrained_models/audio_separator/Kim_Vocal_2.onnx ] \
    || [ ! -s assets/pretrained_models/stable-diffusion-v1-5/unet/diffusion_pytorch_model.safetensors ] \
    || [ ! -s assets/pretrained_models/sd-vae-ft-mse/diffusion_pytorch_model.safetensors ] \
    || [ ! -s assets/pretrained_models/motion_module/mm_sd_v15_v2.ckpt ] \
    || [ ! -s assets/pretrained_models/wav2vec/wav2vec2-base-960h/model.safetensors ] \
    || [ ! -s assets/pretrained_models/face_analysis/models/face_landmarker_v2_with_blendshapes.task ]; then
    HF_ENDPOINT="$HF_MIRROR" "$PYTHON_BIN" -c '
from huggingface_hub import snapshot_download
snapshot_download("fudan-generative-ai/hallo", local_dir="assets/pretrained_models")
'
  else
    echo "  Hallo pretrained_models already present; skipping snapshot_download (set FORCE_WEIGHTS=1 to re-verify)."
  fi
  download_verified "assets/metrics/syncnet_v2.model" "$SYNCNET_SHA" \
    "${HF_MIRROR}/lithiumice/syncnet/resolve/main/syncnet_v2.model" \
    "${HF_MIRROR}/saracen9/syncnet-v2/resolve/main/syncnet_v2.model" \
    "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
  download_verified ".cache/torch/hub/checkpoints/s3fd-619a316812.pth" "$S3FD_SHA" \
    "${HF_MIRROR}/chunyu-li/face-alignment/resolve/main/s3fd-619a316812.pth" \
    "${HF_MIRROR}/n0x1103/s3fd/resolve/main/s3fd-619a316812.pth" \
    "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"
  download_verified ".cache/torch/hub/checkpoints/2DFAN4-cd938726ad.zip" "$FAN2D_SHA" \
    "${HF_MIRROR}/chunyu-li/face-alignment/resolve/main/2DFAN4-cd938726ad.zip" \
    "https://www.adrianbulat.com/downloads/python-fan/2DFAN4-cd938726ad.zip"
else
  echo "  SKIP_WEIGHTS=1 set; expecting weights already placed under assets/ and .cache/."
fi

echo "=== [5/6] Linking Hallo pretrained_models & verifying key checkpoints ==="
for LINK_PATH in "$ROOT/pretrained_models" "$ROOT/vendor/hallo/pretrained_models"; do
  if [ -d "$LINK_PATH" ] && [ ! -L "$LINK_PATH" ]; then
    echo "[ERROR] $LINK_PATH already exists as a real directory; remove or move it before symlinking."
    exit 1
  fi
  ln -sfn "$ROOT/assets/pretrained_models" "$LINK_PATH"
done
HALLO_LINK="$ROOT/vendor/hallo/pretrained_models"
for req_file in \
  "$HALLO_LINK/hallo/net.pth" \
  "$HALLO_LINK/audio_separator/Kim_Vocal_2.onnx" \
  "$HALLO_LINK/stable-diffusion-v1-5/unet/diffusion_pytorch_model.safetensors" \
  "$HALLO_LINK/sd-vae-ft-mse/diffusion_pytorch_model.safetensors" \
  "$HALLO_LINK/motion_module/mm_sd_v15_v2.ckpt" \
  "$HALLO_LINK/wav2vec/wav2vec2-base-960h/model.safetensors" \
  "$ROOT/pretrained_models/face_analysis/models/face_landmarker_v2_with_blendshapes.task" \
  "$ROOT/assets/metrics/syncnet_v2.model" \
  "$ROOT/.cache/torch/hub/checkpoints/s3fd-619a316812.pth"; do
  [ -s "$req_file" ] || { echo "[ERROR] Required weight missing or empty: $req_file"; exit 1; }
done
[ "$(file_sha256 "$ROOT/assets/metrics/syncnet_v2.model")" = "$SYNCNET_SHA" ] \
  || { echo "[ERROR] Corrupted assets/metrics/syncnet_v2.model (SHA-256 mismatch)"; exit 1; }
[ "$(file_sha256 "$ROOT/.cache/torch/hub/checkpoints/s3fd-619a316812.pth")" = "$S3FD_SHA" ] \
  || { echo "[ERROR] Corrupted .cache/torch/hub/checkpoints/s3fd-619a316812.pth (SHA-256 mismatch)"; exit 1; }
if [ -f "$ROOT/.cache/torch/hub/checkpoints/2DFAN4-cd938726ad.zip" ] || { [ -z "$WEIGHTS_ARCHIVE" ] && [ "$SKIP_WEIGHTS" != "1" ]; }; then
  [ -s "$ROOT/.cache/torch/hub/checkpoints/2DFAN4-cd938726ad.zip" ] \
    && [ "$(file_sha256 "$ROOT/.cache/torch/hub/checkpoints/2DFAN4-cd938726ad.zip")" = "$FAN2D_SHA" ] \
    || { echo "[ERROR] Missing or corrupted .cache/torch/hub/checkpoints/2DFAN4-cd938726ad.zip"; exit 1; }
fi

echo "=== [6/6] Running strict GPU, import & activation-checkpointing self-check ==="
REQUIRE_GPU="$REQUIRE_GPU" PYTHONPATH="$ROOT:$ROOT/vendor/hallo:$ROOT/vendor/syncnet_python" "$PYTHON_BIN" - <<'PY'
import os, torch, torchvision, torchaudio, diffusers, transformers, soundfile, pesq, av, decord, moviepy.editor
import mediapipe as mp, insightface, onnxruntime, onnx2torch
from audio_separator.separator import Separator
import hallo, SyncNetModel, syncbreaker
from syncbreaker import huawei_memory
if not (hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")):
    raise RuntimeError(f"mediapipe {getattr(mp, '__version__', '?')} is missing mp.solutions.face_mesh (require mediapipe<0.10.30)")
if os.environ.get("REQUIRE_GPU", "1") == "1" and not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() is False on GPU deployment")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / (1024**3)
    # Execute a real CUDA kernel to verify GPU architecture support (e.g. V100 sm_70)
    val = (torch.randn(16, 16, device="cuda") @ torch.randn(16, 16, device="cuda")).sum().item()
    assert val == val
    print(f"READY: torch={torch.__version__} | torchaudio={torchaudio.__version__} | GPU={props.name} ({gb:.1f} GiB) | ort={onnxruntime.get_available_providers()} | auto_v100_ckpt={gb <= 36.0}")
else:
    print(f"READY (CPU-only override): torch={torch.__version__}")
PY

echo ""
echo "Deployment ready! Choose your cloud access mode:"
echo "  [Huawei Cloud ModelArts] $PYTHON_BIN frontend/serve_preview.py --host 127.0.0.1 --port 8024"
echo "    -> Laptop SSH tunnel:  ssh -N -L 8024:127.0.0.1:8024 -p <port> ma-user@<host>"
echo "  [AutoDL Custom Service]  $PYTHON_BIN frontend/serve_preview.py --host 0.0.0.0 --port 6006 --allow-remote"
echo "    -> Open the AutoDL Console '自定义服务' URL directly in your browser (no SSH tunnel needed)."
