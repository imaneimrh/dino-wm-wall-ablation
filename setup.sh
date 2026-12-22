#!/usr/bin/env bash
# One-time setup on EACH desktop: code, conda env, Wall data, released checkpoints.
set -euo pipefail
source "$(dirname "$0")/config.sh"
mkdir -p "$WORK" "$DATASET_DIR" "$CKPT_BASE" "$RESULTS"
VO="view_only=a56a296ce3b24cceaf408383a175ce28"

# 0) system packages: the conda env compiles a few wheels, and the downloads are zips
PKGS="cmake build-essential linux-libc-dev unzip wget git"
if ! dpkg -s $PKGS >/dev/null 2>&1; then
  sudo apt-get update && sudo apt-get install -y $PKGS
fi

# 1) code
[ -d "$REPO" ] || git clone https://github.com/gaoyuezhou/dino_wm.git "$REPO"

# 2) Wall doesn't need MuJoCo, but env/__init__.py imports PointMaze (mujoco_py) at import time.
#    Make that import optional so we can skip MuJoCo entirely.
if ! grep -q "U_MAZE = None" "$REPO/env/__init__.py"; then
  python3 - "$REPO/env/__init__.py" <<'PY'
import sys; p=sys.argv[1]; s=open(p).read()
s=s.replace("from .pointmaze import U_MAZE",
 "try:\n    from .pointmaze import U_MAZE\nexcept Exception:  # no mujoco_py: PointMaze unavailable, Wall still works\n    U_MAZE = None",1)
open(p,"w").write(s)
PY
  echo "patched env/__init__.py"
fi

# 2b) The decoder is off in our runs, but the repo assumes it exists when saving and loading.
#     Save: skip keys that were never created (decoder_optimizer). Load: skip the empty decoder.
sed -i 's/            for k in self._keys_to_save:/            for k in [k for k in self._keys_to_save if k in self.__dict__]:/' "$REPO/train.py"
sed -i 's/result\[k\] = v.to(device)$/result[k] = v.to(device) if v is not None else None/' "$REPO/plan.py"
grep -q "if k in self.__dict__\]:" "$REPO/train.py" || { echo "ERROR: could not patch train.py (repo changed?)"; exit 1; }
grep -q "if v is not None else None" "$REPO/plan.py" || { echo "ERROR: could not patch plan.py (repo changed?)"; exit 1; }
echo "patched train.py and plan.py"

# 2c) Newer DINOv2 code needs Python 3.10+, the env has 3.9: put the last compatible commit
#     where torch.hub looks for it. The pretrained weights are the same.
DINOV2_COMMIT=e1277af2ba9496fbadf7aec6eba56e8d882d1e35
HUB="${TORCH_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/torch}/hub"
DINOV2="$HUB/facebookresearch_dinov2_main"
if [ ! -d "$DINOV2/.git" ] || [ "$(git -C "$DINOV2" rev-parse HEAD)" != "$DINOV2_COMMIT" ]; then
  mkdir -p "$HUB"
  rm -rf "$DINOV2"
  git clone -q https://github.com/facebookresearch/dinov2.git "$DINOV2"
  git -C "$DINOV2" checkout -q "$DINOV2_COMMIT"
fi
echo "DINOv2 code at $(git -C "$DINOV2" rev-parse --short HEAD)"

# 3) conda env (large: torch 2.3 + CUDA 12.1 wheels; needs NVIDIA driver >= 530)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV_NAME " || conda env create -f "$REPO/environment.yaml"
conda activate "$ENV_NAME"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 4) Wall dataset (1.7 GB) -> $DATASET_DIR/wall_single
if [ ! -f "$DATASET_DIR/wall_single/states.pth" ]; then
  wget -c -O "$WORK/wall_single.zip" "https://osf.io/download/49rnx/?$VO"
  unzip -q -o "$WORK/wall_single.zip" -d "$DATASET_DIR"
  # handle zips that contain an extra top-level folder
  f=$(find "$DATASET_DIR" -name states.pth -path "*wall_single*" | head -1)
  [ "$(dirname "$f")" = "$DATASET_DIR/wall_single" ] || mv "$(dirname "$f")" "$DATASET_DIR/wall_single"
fi
ls "$DATASET_DIR/wall_single"

# 5) Released checkpoints (0.95 GB; PointMaze/PushT/Wall, DINO-patch) -> $CKPT_BASE/outputs/wall
if [ ! -f "$CKPT_BASE/outputs/wall/hydra.yaml" ]; then
  wget -c -O "$WORK/ckpt_outputs.zip" "https://osf.io/download/xvzs4/?$VO"
  unzip -q -o "$WORK/ckpt_outputs.zip" -d "$CKPT_BASE"
  if [ ! -f "$CKPT_BASE/outputs/wall/hydra.yaml" ]; then   # zip layout differs: locate it
    d=$(dirname "$(find "$CKPT_BASE" -path "*wall*/hydra.yaml" | head -1)")
    mkdir -p "$CKPT_BASE/outputs"; mv "$d" "$CKPT_BASE/outputs/wall"
  fi
fi
# released hydra.yaml stores the authors' absolute data path: point it at ours
python "$(dirname "$0")/fix_data_path.py" "$CKPT_BASE/outputs/wall/hydra.yaml" "$DATASET_DIR/wall_single"
ls "$CKPT_BASE/outputs/wall" "$CKPT_BASE/outputs/wall/checkpoints"
echo "SETUP OK"
