# Paths for all scripts. Keep WORK short and OUTSIDE OneDrive. Use forward slashes (Hydra-safe).
$env:WORK        = "C:/dinowm"
$env:REPO        = "$env:WORK/dino_wm"
$env:DATASET_DIR = "$env:WORK/data"
$env:CKPT_BASE   = "$env:WORK/ckpts"
$env:RESULTS     = "$env:WORK/results"
$env:WANDB_MODE  = "offline"
$env:PYTHONUTF8  = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"   # avoids an OpenMP DLL clash some Windows torch installs hit
$ENV_NAME = "dino_wm"
# Windows spawns DataLoader workers and copies the in-memory dataset into each one: keep this low.
$NUM_WORKERS = 2
