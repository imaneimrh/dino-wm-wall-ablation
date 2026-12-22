# DINO-WM on Wall: patch features vs the CLS token

Imane Imrharn and Zyad Fri

This is a small replication of one result from DINO-WM (Zhou et al., *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, ICML 2025), done for a course project.

The review paper we used is Li et al., *A Comprehensive Survey on World Models for Embodied AI* (arXiv 2510.16732). It sorts world models by how they represent space, and puts DINO-WM in the "spatial latent grid" group. That choice is exactly what we test here: a world model built on DINOv2 **patch** features (a grid of vectors) against the same model built on the single **CLS** token (one global vector).

## The claim

In the paper's Table 2, on the Wall environment, the patch model reaches a 0.96 planning success rate and the CLS model 0.58. We wanted to see whether that gap holds up when we train both models ourselves.

## What we did

- We trained two world models from scratch on the authors' public Wall dataset: one on patch features, one on the CLS token. Both use the same seed and the same settings from the paper (H=1, frameskip 5, batch 32, paper learning rates).
- We trained for 20 epochs instead of the paper's ~100, because that is what we could fit overnight. Checkpoints were saved at epochs 5, 10, 15 and 20.
- We turned the image decoder off for both models. Planning only uses the latent states, so the decoder isn't needed, and dropping it saves a lot of compute.
- We evaluated with the paper's planner (MPC with CEM) on 50 start/goal pairs, with three seeds (99, 7, 13).
- We stopped MPC after 5 rounds. The default config keeps replanning until every pair succeeds, and memory grows each round, so an uncapped run can go on for a very long time or crash. Both models get the same cap.

Hardware: two lab desktops, each with one RTX 4500 Ada (24 GB), running Ubuntu 22.04 under WSL. One desktop trained and evaluated the CLS model, the other the patch model.

## Results

Success rate after 5 MPC rounds, 50 pairs per run.

| Model | Epoch | Seed 99 | Seed 7 | Seed 13 | Mean |
|---|---|---|---|---|---|
| Patch | 5 | 0.86 | 0.92 | 0.74 | **0.84** |
| Patch | 10 | 0.86 | 0.90 | 0.94 | **0.90** |
| Patch | 20 | 0.86 | 0.88 | 0.96 | **0.90** |
| CLS | 5 | 0.14 | 0.22 | 0.14 | **0.17** |
| CLS | 10 | 0.26 | 0.18 | 0.24 | **0.23** |
| CLS | 20 | 0.30 | 0.26 | 0.14 | **0.23** |

For reference, the authors' released patch checkpoint (epoch 65) reached 0.54, 0.88 and 0.92 after rounds 1, 2 and 3, then ran out of GPU memory in round 4.

**Takeaway:** the direction of the paper's result holds clearly. The patch model is far ahead of the CLS model at every checkpoint, and after 20 epochs it is already close to the paper's 0.96. Our CLS model scores lower than the paper's 0.58. Two likely reasons are the shorter training and the 5-round cap, but we did not test either.

A side note: a CLS evaluation run took about 15 minutes, a patch run about 85. The patch model predicts a whole grid of features per frame, so planning with it costs more.

## Data and checkpoints

- Wall dataset (from the DINO-WM authors, `wall_single.zip`, 1.7 GB): [OSF](https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28)
- Our trained models, as .tar.gz (epochs 5/10/15/20): [patch model](https://drive.google.com/file/d/1b3iP2EBMfhRfBHGA57-6MdH2686HNT6-/view?usp=sharing), [CLS model](https://drive.google.com/file/d/1wVCIqHQc8I2k-OFYC7RLakXJB1IJTS8r/view?usp=sharing)
- Per-run results: the `results/` folder, one folder per run. Each `logs.json` has `mpc/success_rate` for every MPC round.

## Files

| File | What it does |
|---|---|
| `config.sh` | Paths used by every script (default work folder `~/dinowm`) |
| `setup.sh` | Clones the DINO-WM repo, builds the conda env, downloads the Wall data and the authors' checkpoint |
| `train.sh dino` / `train.sh dino_cls` | Trains one model (patch or CLS), saving checkpoints every 5 epochs |
| `eval.sh` | Runs planning for each checkpoint and seed |
| `collect.py` | Gathers all runs into one CSV |
| `fix_data_path.py` | Small helper used by setup |
| `windows/` | PowerShell versions of the scripts for native Windows. We wrote these first but ended up using WSL, so they were not used for the results. |

## How to run it

```bash
bash setup.sh                              # one time, ~20-40 min
bash train.sh dino_cls                     # desktop A (overnight)
bash train.sh dino                         # desktop B (overnight)
MODELS=wall_dino_cls_e20_s0 PLAN_ARGS="planner.max_iter=5" bash eval.sh   # desktop A
MODELS=wall_dino_e20_s0     PLAN_ARGS="planner.max_iter=5" bash eval.sh   # desktop B
```

`eval.sh` uses epochs 5, 10, 20 and seeds 99, 7, 13 by default. Copy both desktops' `results/runs/` into one folder and run `python collect.py <results> <ckpts>` to get the combined table.

## Fixes we had to make

The original repo didn't run as-is on our machines. These are the changes:

- Installed `cmake build-essential linux-libc-dev unzip` with apt.
- Pinned the DINOv2 torch hub code to commit `e1277af`, the last one that works with Python 3.9.
- `train.py`: `save_ckpt` skips the decoder optimizer when the decoder is off.
- `plan.py`: `load_ckpt` skips the decoder when it is `None`.
- Set `num_workers=2` for the data loader. The default (16) used up the 15 GB of RAM in WSL.
- Made the PointMaze import optional, so MuJoCo isn't needed for Wall.
