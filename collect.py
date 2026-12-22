"""Gather success rates from plan.py runs into results.csv (one row per run) and summary.csv.

Usage: python collect.py <results> [<ckpts>]
<results> holds the run folders, either directly or in a runs/ subfolder.
<ckpts> is optional: with it, the encoder is read from each model's hydra.yaml, otherwise from its name.
"""
import csv, json, sys, statistics
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit("usage: python collect.py <results> [<ckpts>]")
results = Path(sys.argv[1])
ckpt_base = Path(sys.argv[2]) if len(sys.argv) > 2 else None
runs = results / "runs" if (results / "runs").is_dir() else results


def encoder_of(model):
    cfg_path = ckpt_base / "outputs" / model / "hydra.yaml" if ckpt_base else None
    if cfg_path and cfg_path.exists():
        from omegaconf import OmegaConf
        key = OmegaConf.load(cfg_path).encoder.get("feature_key", "")
        return "patch" if key == "x_norm_patchtokens" else "cls"
    return "cls" if "_cls" in model else "patch"  # wall, wall_dino_*: patch; wall_dino_cls_*: cls


rows = []
for run in sorted(runs.glob("*__e*__s*__n*")):
    log = run / "logs.json"
    if not run.is_dir() or not log.exists():
        continue
    model, e, s, n = run.name.split("__")
    lines = [json.loads(l) for l in log.read_text().strip().splitlines()]
    # MPC success is cumulative per iteration; the run may stop early (OOM / max_iter), so keep the curve
    mpc = [l["mpc/success_rate"] for l in lines if "mpc/success_rate" in l]
    fin = [l["final_eval/success_rate"] for l in lines if "final_eval/success_rate" in l]
    sr_at = lambda k: mpc[k - 1] if k <= len(mpc) else ""  # blank = run never got there
    rows.append(dict(model=model, encoder=encoder_of(model), epoch=e[1:], seed=s[1:], n_evals=n[1:],
                     finished=bool(fin), mpc_iters=len(mpc),
                     success_rate=fin[-1] if fin else (mpc[-1] if mpc else ""),
                     **{f"sr_iter{k}": sr_at(k) for k in range(1, 9)}))
if not rows:
    sys.exit("no finished runs found")
with open(results / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

groups = {}
for r in rows:
    if r["success_rate"] != "":
        groups.setdefault((r["model"], r["encoder"], r["epoch"]), []).append(float(r["success_rate"]))
with open(results / "summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "encoder", "epoch", "n_seeds", "mean_sr", "std_sr"])
    for (m, enc, e), v in sorted(groups.items()):
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        w.writerow([m, enc, e, len(v), f"{statistics.mean(v):.3f}", f"{sd:.3f}"])
        print(f"{m:28s} {enc:5s} epoch {e:>6s}  SR {statistics.mean(v):.3f} ± {sd:.3f}  (n_seeds={len(v)})")
for r in rows:
    print(f"{r['model']} e{r['epoch']} s{r['seed']}: MPC iters {r['mpc_iters']}, finished={r['finished']}, "
          "curve " + " ".join(str(r[f'sr_iter{k}']) for k in range(1, 9)))
print(f"wrote {results/'results.csv'} and {results/'summary.csv'}")
