"""Copy the two example records of the decomposition figure from the local shards into data/example_regions.npz."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["MTF_ROOT"])  # data root that holds manifest/ and shards/
EXAMPLES = (("flaring", 11149, "2024.05.07_08:00:00_TAI"), ("quiet", 12657, "2025.01.31_11:00:00_TAI"))

out = {}
for name, harp, t_rec in EXAMPLES:
    z = np.load(ROOT / "shards" / f"{harp}.npz", allow_pickle=False)
    i = list(z["t_rec"]).index(t_rec)
    out[f"{name}_raw"] = z["raw"][i].astype(np.float32)
    out[f"{name}_membership"] = z["membership"][i]
    out[f"{name}_geometry"] = z["geometry"][i]
    out[f"{name}_flux"] = np.float64(z["total_unsigned_flux"][i])
    out[f"{name}_id"] = np.array(f"{harp} {t_rec}")
np.savez_compressed(Path(sys.argv[1]), **out)
print({k: v.shape for k, v in out.items()})
