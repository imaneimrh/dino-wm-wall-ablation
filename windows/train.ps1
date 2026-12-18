# Desktop A:  powershell -ExecutionPolicy Bypass -File train.ps1 dino_cls
# Desktop B:  powershell -ExecutionPolicy Bypass -File train.ps1 dino
# Smoke test: powershell -ExecutionPolicy Bypass -File train.ps1 dino_cls -Smoke
param([Parameter(Mandatory)][ValidateSet("dino","dino_cls")][string]$Enc,
      [int]$Epochs = 20, [int]$SaveEvery = 5, [int]$Seed = 0, [string]$Decoder = "False", [switch]$Smoke)
. "$PSScriptRoot/config.ps1"
$name = "wall_${Enc}_e${Epochs}_s${Seed}"
$extra = @()
if ($Smoke) { $Epochs = 1; $SaveEvery = 1; $name = "smoke_$Enc"; $extra = @("env.dataset.n_rollout=20") }
Set-Location $env:REPO
nvidia-smi --query-gpu=name,memory.total --format=csv
# hydra/launcher=basic: the repo's configs default to a SLURM launcher; this forces a plain local run.
conda run --no-capture-output -n $ENV_NAME python train.py --config-name train.yaml `
  hydra/launcher=basic env=wall frameskip=5 num_hist=1 encoder=$Enc `
  training.epochs=$Epochs training.save_every_x_epoch=$SaveEvery training.seed=$Seed `
  has_decoder=$Decoder env.num_workers=$NUM_WORKERS `
  "ckpt_base_path='$env:CKPT_BASE'" "hydra.run.dir='$env:CKPT_BASE/outputs/$name'" @extra 2>&1 |
  Tee-Object -FilePath "$env:WORK/train_$name.log"
Get-ChildItem "$env:CKPT_BASE/outputs/$name/checkpoints"
