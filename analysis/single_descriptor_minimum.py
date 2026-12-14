"""Apply the single-quantity forecasts to the 2017-2021 records at the thresholds frozen on validation records.

Reads the thresholds from data/single_descriptor.json, so nothing is fitted on the new period.
Usage: python single_descriptor_minimum.py NEW_ROOT OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mtfsolarnet.features import descriptor_features

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FROZEN = json.loads((Path(__file__).parent / "data" / "single_descriptor.json").read_text())
RNG = np.random.default_rng(0)

man = pd.read_csv(ROOT / "manifest" / "records.csv", usecols=["harpnum", "t_rec", "label_rank"])
rows = []
for harp, grp in man.groupby("harpnum"):
    z = np.load(ROOT / "shards" / f"{harp}.npz", allow_pickle=False)
    idx = pd.Series(np.arange(len(z["t_rec"])), index=z["t_rec"])
    g = grp[grp.t_rec.isin(idx.index)]
    i = idx[g.t_rec].to_numpy()
    f = descriptor_features(z["descriptors"][i], z["geometry"][i, 4])
    rows.append(pd.DataFrame({"harpnum": harp, "year": g.t_rec.str[:4].astype(int).to_numpy(),
                              "y": g.label_rank.to_numpy() >= 2, "ropi_flux_t1": f[:, 4],
                              "flux": np.log(z["total_unsigned_flux"][i])}))
df = pd.concat(rows, ignore_index=True)


def rates(y, s, thr):
    p = s >= thr
    return float(p[y].mean()) if y.any() else float("nan"), float(p[~y].mean())


harps = df.harpnum.unique()
groups = {h: np.flatnonzero(df.harpnum.to_numpy() == h) for h in harps}
draws = [np.concatenate([groups[h] for h in RNG.choice(harps, len(harps))]) for _ in range(1000)]
out = {"n": len(df), "harps": len(harps), "rate": float(df.y.mean()), "positives": int(df.y.sum()),
       "positive_harps": int(df[df.y].harpnum.nunique()),
       "per_year": {int(k): {"n": len(g), "harps": int(g.harpnum.nunique()), "positives": int(g.y.sum())}
                    for k, g in df.groupby("year")}}
y = df.y.to_numpy()
for col in ("ropi_flux_t1", "flux"):
    thr, s = FROZEN[col]["threshold"], df[col].to_numpy()
    pod, pofd = rates(y, s, thr)
    boot = [np.subtract(*rates(y[d], s[d], thr)) for d in draws]
    out[col] = {"threshold": thr, "tss": pod - pofd, "ci": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
                "pod": pod, "pofd": pofd, "roc_auc": float(roc_auc_score(y, s)),
                "per_year": {int(k): dict(zip(("pod", "pofd"), rates(g.y.to_numpy(), g[col].to_numpy(), thr)))
                             for k, g in df.groupby("year")}}
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
