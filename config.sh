# Edit these paths once; every script sources this file.
export WORK=${WORK:-$HOME/dinowm}            # everything lives here
export REPO=$WORK/dino_wm                    # code
export DATASET_DIR=$WORK/data                # wall_single/ ends up here
export CKPT_BASE=$WORK/ckpts                 # models in $CKPT_BASE/outputs/<name>/
export RESULTS=${RESULTS:-$WORK/results}
export WANDB_MODE=offline                    # no wandb account needed
export ENV_NAME=dino_wm
