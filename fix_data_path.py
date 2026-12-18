"""Rewrite env.dataset.data_path in a model's hydra.yaml (released ckpts point to the authors' cluster)."""
import sys
from omegaconf import OmegaConf
path, data = sys.argv[1], sys.argv[2]
cfg = OmegaConf.load(path)
old = cfg.env.dataset.data_path
cfg.env.dataset.data_path = data
OmegaConf.save(cfg, path)
print(f"data_path: {old} -> {data}")
