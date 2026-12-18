# One-time setup on each Windows desktop (no admin needed). Run from this folder:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
. "$PSScriptRoot/config.ps1"
New-Item -ItemType Directory -Force $env:WORK, $env:DATASET_DIR, $env:CKPT_BASE, $env:RESULTS | Out-Null
$VO = "view_only=a56a296ce3b24cceaf408383a175ce28"

# 1) code (zip download, so git isn't required)
if (-not (Test-Path "$env:REPO/train.py")) {
  curl.exe -L -o "$env:WORK/repo.zip" "https://codeload.github.com/gaoyuezhou/dino_wm/zip/refs/heads/main"
  tar.exe -xf "$env:WORK/repo.zip" -C $env:WORK
  Rename-Item "$env:WORK/dino_wm-main" "dino_wm"
}
# Make the PointMaze/MuJoCo import optional (MuJoCo isn't available on Windows; Wall doesn't need it)
$init = "$env:REPO/env/__init__.py"; $s = Get-Content $init -Raw
if ($s -notmatch "U_MAZE = None") {
  $s = $s.Replace("from .pointmaze import U_MAZE", "try:`n    from .pointmaze import U_MAZE`nexcept Exception:`n    U_MAZE = None")
  [IO.File]::WriteAllText($init, $s); "patched env/__init__.py"
}

# plan.py imports submitit (only used for SLURM jobs); make it optional in case it fails on Windows
$plan = "$env:REPO/plan.py"; $p = Get-Content $plan -Raw
if ($p -notmatch "submitit = None") {
  $p = $p.Replace("import submitit`n", "try:`n    import submitit`nexcept Exception:`n    submitit = None`n")
  [IO.File]::WriteAllText($plan, $p); "patched plan.py"
}

# 2) conda env. environment.yaml is Linux-only (pinned Linux builds), so build a minimal env instead.
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
  throw "conda not found: install Miniconda for 'Just Me' (no admin), open 'Anaconda PowerShell Prompt', rerun."
}
if (-not ((conda env list) -match "^$ENV_NAME\s")) { conda create -y -n $ENV_NAME python=3.9 }
conda run -n $ENV_NAME pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
conda run -n $ENV_NAME pip install numpy==1.26.4 hydra-core==1.2.0 omegaconf==2.3.0 hydra-submitit-launcher==1.2.0 `
  submitit==1.5.1 accelerate==0.26.1 wandb==0.13.1 einops==0.4.1 gym==0.23.1 cloudpickle==2.1.0 `
  opencv-python==4.6.0.66 imageio==2.34.1 imageio-ffmpeg==0.4.9 moviepy==1.0.3 matplotlib==3.5.3 `
  scikit-image==0.19.3 scipy==1.13.1 tqdm pillow h5py pygame==2.5.2 pymunk==6.8.0 shapely==2.0.3 protobuf==3.20.3
conda run -n $ENV_NAME python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

# 3) Wall data (1.7 GB)
if (-not (Test-Path "$env:DATASET_DIR/wall_single/states.pth")) {
  curl.exe -L -o "$env:WORK/wall_single.zip" "https://osf.io/download/49rnx/?$VO"
  tar.exe -xf "$env:WORK/wall_single.zip" -C $env:DATASET_DIR
  $f = Get-ChildItem $env:DATASET_DIR -Recurse -Filter states.pth | Select-Object -First 1
  if ($f.Directory.FullName -ne (Resolve-Path "$env:DATASET_DIR/wall_single" -ErrorAction SilentlyContinue).Path) {
    Move-Item $f.Directory.FullName "$env:DATASET_DIR/wall_single" }
}
# 4) Released checkpoints (0.95 GB)
if (-not (Test-Path "$env:CKPT_BASE/outputs/wall/hydra.yaml")) {
  curl.exe -L -o "$env:WORK/ckpt_outputs.zip" "https://osf.io/download/xvzs4/?$VO"
  tar.exe -xf "$env:WORK/ckpt_outputs.zip" -C $env:CKPT_BASE
  if (-not (Test-Path "$env:CKPT_BASE/outputs/wall/hydra.yaml")) {
    $h = Get-ChildItem $env:CKPT_BASE -Recurse -Filter hydra.yaml | Where-Object { $_.Directory.Name -like "wall*" } | Select-Object -First 1
    New-Item -ItemType Directory -Force "$env:CKPT_BASE/outputs" | Out-Null
    Move-Item $h.Directory.FullName "$env:CKPT_BASE/outputs/wall" }
}
conda run -n $ENV_NAME python "$PSScriptRoot/../fix_data_path.py" "$env:CKPT_BASE/outputs/wall/hydra.yaml" "$env:DATASET_DIR/wall_single"
Get-ChildItem "$env:CKPT_BASE/outputs/wall/checkpoints"
"SETUP OK"
