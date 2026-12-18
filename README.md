# DINO-WM Wall encoder ablation (patch vs CLS)

**Claim:** DINOv2 *patch* features beat the global *CLS* token for planning on Wall.
Paper Table 2: patch **0.96** vs CLS **0.58** success rate (50 start/goal pairs, MPC-CEM).

The released checkpoint was trained for 100 epochs, and we can't afford that. So we train **both** encoders
with the same short schedule (same seed, data split and settings) and compare them at matched epochs.

## Files
| file | what |
|---|---|
| `config.sh` | paths (edit `WORK` if you like; default `~/dinowm`) |
| `setup.sh` | clone repo, conda env, Wall data (1.7 GB), released ckpts (0.95 GB) |
| `train.sh dino\|dino_cls` | train one model; ckpts at epochs 5/10/15/20 |
| `eval.sh` | plan with every ckpt × seed, write `results/results.csv` + `summary.csv` |
| `collect.py`, `fix_data_path.py` | helpers called by the scripts |

## Steps (both desktops unless noted)
```bash
nvidia-smi                       # need an NVIDIA GPU, driver >= 530 (CUDA 12.1 wheels)
bash setup.sh                    # ~20-40 min, mostly the conda env
SMOKE=1 bash train.sh dino_cls   # 1 epoch on 20 trajectories: catches crashes before the overnight run
```
0. **Sanity check (either desktop):** released patch model should score about 0.96.
   `MODELS=wall SEEDS=99 bash eval.sh`
1. **Overnight training:**
   Desktop A: `nohup bash train.sh dino_cls > A.out 2>&1 &`
   Desktop B: `nohup bash train.sh dino     > B.out 2>&1 &`
   Check the time of epoch 1 in the log (tqdm). If 20 epochs won't fit before morning, restart with `EPOCHS=10`.
   The value must be the same on both desktops.
2. **Eval** (split the work: one model per desktop):
   A: `MODELS=wall_dino_cls_e20_s0 bash eval.sh`
   B: `MODELS=wall_dino_e20_s0 bash eval.sh`
   Defaults: epochs `5 10 20`, seeds `99 7 13`, 50 evals each. Override with `EPOCHS_LIST="10 20" SEEDS=99`.
   Copy B's `results/runs/*` into A's `results/runs/`, then run `python collect.py ~/dinowm/results ~/dinowm/ckpts`
   for the combined CSV.

## Notes / choices to mention in the talk
- **Only change vs paper: the epoch count.** Everything else follows the paper's Wall setup: H=1, frameskip 5, batch 32, paper LRs.
- **Decoder is off** (`has_decoder=False`). Planning uses latent states only, and in the paper the decoder's gradients
  don't reach the predictor anyway. Dropping it saves a lot of compute and is identical for both models.
  To match the paper exactly, use `DECODER=True`.
- **MuJoCo is not needed.** `setup.sh` makes the PointMaze import optional, a one-line try/except in `env/__init__.py`.
- **wandb runs offline**, so no account is needed.
- **Resuming:** rerunning `train.sh` with the same name resumes from `model_latest.pth`, but it then trains
  EPOCHS *more* epochs. Delete `ckpts/outputs/<name>` to start clean.
- **Eval seeds:** `plan.py` uses `seed*n+1` per episode, so different seeds give mostly different start/goal pairs.

## Optional second claim (eval-only, released ckpt)
Table 10, Wall: open-loop CEM **0.74** vs MPC **0.96**. MPC is step 0 above. For CEM:
`RESULTS=~/dinowm/results_cem MODELS=wall SEEDS=99 PLAN_CFG=plan.yaml PLAN_ARGS="planner=cem goal_source=random_state" bash eval.sh`
(The repo doesn't record which exact settings produced Table 10's CEM number. Report this as "our CEM config".)

## Not verified
I checked config names, paths and checkpoint naming against the repo's `main` branch, but I haven't run any of this.
I had no GPU. The things most likely to need a fix:
- the folder layout inside the OSF zips (`setup.sh` tries to locate it);
- the conda env solve on your machine.

## Windows (native PowerShell, no WSL): `windows/` folder
Run from an **Anaconda PowerShell Prompt**, in the `windows` folder:
```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
powershell -ExecutionPolicy Bypass -File train.ps1 dino_cls -Smoke      # crash test
powershell -ExecutionPolicy Bypass -File eval.ps1 -Models wall -Seeds 99   # sanity, expect ~0.96
powershell -ExecutionPolicy Bypass -File train.ps1 dino_cls   # desktop A  (B: dino)
powershell -ExecutionPolicy Bypass -File eval.ps1 -Models wall_dino_cls_e20_s0
```
Windows pitfalls the scripts already handle:
- **Conda env:** `environment.yaml` is Linux-only (pinned Linux builds, MuJoCo, TensorFlow). Setup builds a minimal Python 3.9 env instead.
  If you hit `ModuleNotFoundError: X`, run `conda run -n dino_wm pip install X`.
- **Torch:** installs the official cu121 wheel. Driver 596 / CUDA 13.2 can run it, and the Ada GPU is supported.
- **SLURM launcher:** the repo's configs default to it, so every command adds `hydra/launcher=basic`. The `submitit` import is made optional.
- **Paths:** use `C:/dinowm` with forward slashes and quoted Hydra values. Don't put the work folder in OneDrive.
- **DataLoader workers:** Windows *spawns* workers and copies the in-memory Wall dataset into each one, so `num_workers=2` (repo default is 16).
  If it hangs or runs out of RAM, set `$NUM_WORKERS = 0` in `config.ps1`.
- **MuJoCo/rendering:** not needed. Wall renders with numpy/torch, and the PointMaze import is made optional.
- **Overnight:** set the PC to never sleep and pause Windows Update. Lock the screen, but don't sign out.

## GPU: RTX 4500 Ada, 24 GB
- **Memory isn't the limit.** Batch 32 with a frozen ViT-S and a 19M-param predictor uses only a few GB.
- **Don't raise the batch size.** The paper's learning rates are tuned for 32, and changing it adds a confound.
- **Spend spare time on more epochs instead,** for example `-Epochs 30` on both desktops. Decide after timing epoch 1.
