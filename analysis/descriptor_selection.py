"""Rank the 64 tier descriptors and the total flux by ROC-AUC on the validation records (cycle 24, 2015-2016).

The descriptor used as a single forecast is chosen without the test set. Writes the
validation ranking next to the test ROC-AUC of every descriptor, so the two orderings can be compared.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mtfsolarnet.descriptors import DESCRIPTOR_NAMES
from mtfsolarnet.features import descriptor_features

ROOT = Path(os.environ["MTF_ROOT"])  # data root that holds manifest/ and shards/
COLUMNS = [f"t{t}_{d}" for t in range(1, 5) for d in DESCRIPTOR_NAMES]


def load(split: str) -> pd.DataFrame:
    man = pd.read_csv(ROOT / "manifest" / "records.csv", usecols=["harpnum", "t_rec", "split", "label_rank"])
    rows = []
    for harp, grp in man[man.split == split].groupby("harpnum"):
        z = np.load(ROOT / "shards" / f"{harp}.npz", allow_pickle=False)
        if len(z["t_rec"]) == 0:
            continue
        idx = pd.Series(np.arange(len(z["t_rec"])), index=z["t_rec"])
        g = grp[grp.t_rec.isin(idx.index)]
        i = idx[g.t_rec].to_numpy()
        feats = descriptor_features(z["descriptors"][i], z["geometry"][i, 4])[:, :64]
        rows.append(pd.DataFrame({"y": g.label_rank.to_numpy() >= 2, "flux": z["total_unsigned_flux"][i]})
                    .join(pd.DataFrame(feats, columns=COLUMNS)))
    return pd.concat(rows, ignore_index=True)


def aucs(df: pd.DataFrame) -> dict:
    y = df.y.to_numpy()
    q = pd.qcut(df.flux, 5, labels=False).to_numpy()
    out = {}
    for col in ["flux", *COLUMNS]:
        x = df[col].to_numpy()
        within = [float(roc_auc_score(y[q == k], x[q == k])) for k in range(5) if 0 < y[q == k].sum() < (q == k).sum()]
        out[col] = {"overall": float(roc_auc_score(y, x)), "within": float(np.mean(within))}
    return out


val, test = aucs(load("val")), aucs(load("test"))
ranking = sorted(COLUMNS, key=lambda c: -val[c]["overall"])
result = {"selected_on_val": ranking[0], "val_ranking": ranking, "val": val, "test": test}
Path(sys.argv[1]).write_text(json.dumps(result, indent=1))
print("flux val/test:", val["flux"], test["flux"])
for c in ranking[:8]:
    print(c, "val", round(val[c]["overall"], 4), round(val[c]["within"], 4), "| test", round(test[c]["overall"], 4), round(test[c]["within"], 4))
print("above flux on val:", sum(val[c]["overall"] > val["flux"]["overall"] for c in COLUMNS),
      "within:", sum(val[c]["within"] > val["flux"]["within"] for c in COLUMNS))
print("best by val within:", max(COLUMNS, key=lambda c: val[c]["within"]))
from scipy.stats import spearmanr
print("rank corr val vs test overall:", spearmanr([val[c]["overall"] for c in COLUMNS], [test[c]["overall"] for c in COLUMNS])[0])
