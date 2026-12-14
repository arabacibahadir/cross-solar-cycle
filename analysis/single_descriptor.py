"""Test TSS of single quantities (tier-1 RoPI flux, total flux) at a threshold frozen on validation records.

Records, not windowed samples: every processed record of the split with its 24-h label. Writes data/single_descriptor.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mtfsolarnet.features import descriptor_features

ROOT = Path(os.environ["MTF_ROOT"])  # data root that holds manifest/ and shards/
RNG = np.random.default_rng(0)


def load(split: str) -> pd.DataFrame:
    man = pd.read_csv(ROOT / "manifest" / "records.csv", usecols=["harpnum", "t_rec", "split", "label_rank", "noaa_num"])
    rows = []
    for harp, grp in man[man.split == split].groupby("harpnum"):
        z = np.load(ROOT / "shards" / f"{harp}.npz", allow_pickle=False)
        idx = pd.Series(np.arange(len(z["t_rec"])), index=z["t_rec"])
        g = grp[grp.t_rec.isin(idx.index)]
        i = idx[g.t_rec].to_numpy()
        f = descriptor_features(z["descriptors"][i], z["geometry"][i, 4])
        rows.append(pd.DataFrame({"harpnum": harp, "y": g.label_rank.to_numpy() >= 2, "noaa_num": g.noaa_num.to_numpy(),
                                  "ropi_flux_t1": f[:, 4], "ropi_flux_t4": f[:, 48 + 4],
                                  "ropi_present_t4": z["descriptors"][i, 3, 2] > 0,
                                  "flux": np.log(z["total_unsigned_flux"][i])}))
    return pd.concat(rows, ignore_index=True)


def tss(y, s, thr):
    p = s >= thr
    return p[y].mean() - p[~y].mean()


def best_threshold(y, s):
    order = np.argsort(-s)
    ys, ss = y[order], s[order]
    tp, fp = np.cumsum(ys), np.cumsum(~ys)
    t = tp / ys.sum() - fp / (~ys).sum()
    k = int(np.argmax(t))
    return float(ss[k])


val, test = load("val"), load("test")
out = {"n_val": len(val), "n_test": len(test), "test_rate": float(test.y.mean()),
       "ropi_t4_present_test": float(test.ropi_present_t4.mean())}
harps = test.harpnum.unique()
groups = {h: np.flatnonzero(test.harpnum.to_numpy() == h) for h in harps}
for col in ("ropi_flux_t1", "flux"):
    thr = best_threshold(val.y.to_numpy(), val[col].to_numpy())
    y, s = test.y.to_numpy(), test[col].to_numpy()
    boot = []
    for _ in range(1000):
        idx = np.concatenate([groups[h] for h in RNG.choice(harps, len(harps))])
        boot.append(tss(y[idx], s[idx], thr))
    single = test.noaa_num.to_numpy() == 1
    out[col] = {"threshold": thr, "test_tss": float(tss(y, s, thr)), "ci": [float(np.percentile(boot, 2.5)),
                float(np.percentile(boot, 97.5))], "test_tss_single_noaa": float(tss(y[single], s[single], thr))}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
