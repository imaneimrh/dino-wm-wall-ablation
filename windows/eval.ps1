# Sanity check:  powershell -ExecutionPolicy Bypass -File eval.ps1 -Models wall -Seeds 99
# Your models:   powershell -ExecutionPolicy Bypass -File eval.ps1 -Models wall_dino_cls_e20_s0
# Smoke test:    add -NEvals 2
param([Parameter(Mandatory)][string[]]$Models, [string[]]$EpochsList = @("5","10","20"),
      [int[]]$Seeds = @(99,7,13), [int]$NEvals = 50, [string]$PlanCfg = "plan_wall.yaml", [string[]]$PlanArgs = @())
. "$PSScriptRoot/config.ps1"
Set-Location $env:REPO
New-Item -ItemType Directory -Force "$env:RESULTS/runs" | Out-Null
foreach ($m in $Models) {
  $el = if ($m -eq "wall") { @("latest") } else { $EpochsList }
  foreach ($e in $el) {
    if (-not (Test-Path "$env:CKPT_BASE/outputs/$m/checkpoints/model_$e.pth")) { "skip $m e$e (no ckpt)"; continue }
    foreach ($s in $Seeds) {
      $out = "$env:RESULTS/runs/${m}__e${e}__s${s}__n${NEvals}"
      if (Test-Path "$out/logs.json") { "done: $out"; continue }
      "=== $m epoch=$e seed=$s"
      conda run --no-capture-output -n $ENV_NAME python plan.py --config-name $PlanCfg hydra/launcher=basic @PlanArgs `
        model_name=$m model_epoch=$e seed=$s n_evals=$NEvals `
        "ckpt_base_path='$env:CKPT_BASE'" "hydra.run.dir='$out'" 2>&1 | Tee-Object -FilePath "$out.log" | Select-String "Success rate|Error"
      if (-not (Test-Path "$out/logs.json")) { "!! FAILED: see $out.log" }
    }
  }
}
conda run --no-capture-output -n $ENV_NAME python "$PSScriptRoot/../collect.py" $env:RESULTS $env:CKPT_BASE
