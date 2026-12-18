"""Gather success rates from plan.py runs into results.csv (one row per run) and summary.csv."""
import csv, json, sys, statistics
from pathlib import Path
from omegaconf import OmegaConf

results, ckpt_base = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for run in sorted((results / "runs").glob("*__e*__s*__n*")):
    log = run / "logs.json"
    if not run.is_dir() or not log.exists():
        continue
    model, e, s, n = run.name.split("__")
    last = json.loads(log.read_text().strip().splitlines()[-1])
    cfg = OmegaConf.load(ckpt_base / "outputs" / model / "hydra.yaml")
    enc = "patch" if cfg.encoder.get("feature_key", "") == "x_norm_patchtokens" else "cls"
    rows.append(dict(model=model, encoder=enc, epoch=e[1:], seed=s[1:], n_evals=n[1:],
                     success_rate=last["final_eval/success_rate"]))
if not rows:
    sys.exit("no finished runs found")
with open(results / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

groups = {}
for r in rows:
    groups.setdefault((r["model"], r["encoder"], r["epoch"]), []).append(float(r["success_rate"]))
with open(results / "summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "encoder", "epoch", "n_seeds", "mean_sr", "std_sr"])
    for (m, enc, e), v in sorted(groups.items()):
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        w.writerow([m, enc, e, len(v), f"{statistics.mean(v):.3f}", f"{sd:.3f}"])
        print(f"{m:28s} {enc:5s} epoch {e:>6s}  SR {statistics.mean(v):.3f} ± {sd:.3f}  (n_seeds={len(v)})")
print(f"wrote {results/'results.csv'} and {results/'summary.csv'}")
