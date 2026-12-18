#!/usr/bin/env bash
# Planning eval (MPC-CEM, plan_wall.yaml = paper's Wall setting, 50 start/goal pairs)
# over models x checkpoints x seeds, then writes $RESULTS/results.csv + summary.csv.
# Resumable: finished runs (logs.json present) are skipped.
#   Sanity check on released ckpt:  MODELS=wall EPOCHS_LIST=latest SEEDS=99 bash eval.sh
#   Your models (on any desktop):   MODELS="wall_dino_cls_e20_s0 wall_dino_e20_s0" bash eval.sh
#   Smoke test:                     SMOKE=1 MODELS=wall EPOCHS_LIST=latest bash eval.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
HERE=$(cd "$(dirname "$0")" && pwd)
MODELS=${MODELS:?set MODELS, e.g. MODELS=\"wall wall_dino_cls_e20_s0\"}
EPOCHS_LIST=${EPOCHS_LIST:-"5 10 20"}   # checkpoint epochs (use 'latest' for the released one)
SEEDS=${SEEDS:-"99 7 13"}               # 99 is the paper config's default
N_EVALS=${N_EVALS:-50}
PLAN_CFG=${PLAN_CFG:-plan_wall.yaml}   # optional: other plan config
PLAN_ARGS=${PLAN_ARGS:-}              # optional: extra hydra overrides, e.g. "planner=cem"
[ "${SMOKE:-0}" = 1 ] && { N_EVALS=2; SEEDS=99; }
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV_NAME"
cd "$REPO"
mkdir -p "$RESULTS/runs"
for M in $MODELS; do
  [ "$M" = wall ] && EL=latest || EL=$EPOCHS_LIST
  for E in $EL; do
    [ -f "$CKPT_BASE/outputs/$M/checkpoints/model_$E.pth" ] || { echo "skip $M e$E (no ckpt)"; continue; }
    for S in $SEEDS; do
      OUT="$RESULTS/runs/${M}__e${E}__s${S}__n${N_EVALS}"
      [ -f "$OUT/logs.json" ] && { echo "done: $OUT"; continue; }
      echo "=== $M epoch=$E seed=$S"
      python plan.py --config-name "$PLAN_CFG" $PLAN_ARGS \
        model_name="$M" model_epoch="$E" seed="$S" n_evals="$N_EVALS" \
        ckpt_base_path="$CKPT_BASE" "hydra.run.dir=$OUT" 2>&1 | tee "$OUT.log" | grep -E "Success rate|Error|error" || true
      [ -f "$OUT/logs.json" ] || echo "!! FAILED: see $OUT.log"
    done
  done
done
python "$HERE/collect.py" "$RESULTS" "$CKPT_BASE"
