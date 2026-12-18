#!/usr/bin/env bash
# Train one Wall world model with the SAME short schedule for both encoders.
#   Desktop A:  bash train.sh dino_cls
#   Desktop B:  bash train.sh dino
#   Smoke test: SMOKE=1 bash train.sh dino_cls   (1 epoch, 20 trajectories, ~minutes)
# Env vars: EPOCHS (default 20), SAVE_EVERY (5), SEED (0), DECODER (False).
set -euo pipefail
source "$(dirname "$0")/config.sh"
ENC=${1:?usage: train.sh dino|dino_cls}
EPOCHS=${EPOCHS:-20}; SAVE_EVERY=${SAVE_EVERY:-5}; SEED=${SEED:-0}
# Planning only uses latents, so the image decoder isn't needed; dropping it roughly halves
# compute. Same choice for both models, so the comparison stays fair. DECODER=True restores it.
DECODER=${DECODER:-False}
EXTRA=()
NAME="wall_${ENC}_e${EPOCHS}_s${SEED}"
if [ "${SMOKE:-0}" = 1 ]; then EPOCHS=1; SAVE_EVERY=1; NAME="smoke_${ENC}"; EXTRA+=(env.dataset.n_rollout=20 env.num_workers=2); fi
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV_NAME"
cd "$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
# Same settings as the paper for Wall (Table 12: H=1, frameskip=5), only epochs reduced.
python train.py --config-name train.yaml \
  env=wall frameskip=5 num_hist=1 encoder="$ENC" \
  training.epochs="$EPOCHS" training.save_every_x_epoch="$SAVE_EVERY" training.seed="$SEED" \
  has_decoder="$DECODER" env.num_workers=2 \
  ckpt_base_path="$CKPT_BASE" \
  "hydra.run.dir=$CKPT_BASE/outputs/$NAME" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$WORK/train_${NAME}.log"
echo "checkpoints: $CKPT_BASE/outputs/$NAME/checkpoints"; ls "$CKPT_BASE/outputs/$NAME/checkpoints"
