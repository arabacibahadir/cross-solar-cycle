"""Univariate ROC-AUC of every tier descriptor on the cycle-25 test records, overall and within flux quintiles."""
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
OUT = Path(sys.argv[1])

man = pd.read_csv(ROOT / "manifest" / "records.csv", usecols=["harpnum", "t_rec", "split", "label_rank", "noaa_num"])
test = man[man.split == "test"]
rows = []
for harp, grp in test.groupby("harpnum"):
    z = np.load(ROOT / "shards" / f"{harp}.npz", allow_pickle=False)
    if len(z["t_rec"]) == 0:
        continue
    idx = pd.Series(np.arange(len(z["t_rec"])), index=z["t_rec"])
    g = grp[grp.t_rec.isin(idx.index)]
    i = idx[g.t_rec].to_numpy()
    feats = descriptor_features(z["descriptors"][i], z["geometry"][i, 4])[:, :64]
    geo = z["geometry"][i]
    rows.append(pd.DataFrame({"harpnum": harp, "label_rank": g.label_rank.to_numpy(), "noaa_num": g.noaa_num.to_numpy(),
                              "flux": z["total_unsigned_flux"][i], "height": geo[:, 0], "width": geo[:, 1]})
                .join(pd.DataFrame(feats, columns=[f"t{t}_{d}" for t in range(1, 5) for d in DESCRIPTOR_NAMES])))
df = pd.concat(rows, ignore_index=True)
y = (df.label_rank >= 2).to_numpy()
q = pd.qcut(df.flux, 5, labels=False).to_numpy()
print(f"records {len(df)}, HARPs {df.harpnum.nunique()}, M+ rate {y.mean():.4f}")


def auc(x, mask=None):
    m = np.ones(len(x), bool) if mask is None else mask
    return float(roc_auc_score(y[m], x[m]))


res = {"n": int(len(df)), "n_harps": int(df.harpnum.nunique()), "rate": float(y.mean()),
       "pos_per_quintile": [int(y[q == k].sum()) for k in range(5)],
       "ref": {name: {"overall": auc(df[name].to_numpy()), "within": [auc(df[name].to_numpy(), q == k) for k in range(5)]}
               for name in ("flux", "height", "width")},
       "desc": {}}
for col in df.columns[6:]:
    x = df[col].to_numpy()
    res["desc"][col] = {"overall": auc(x), "within": [auc(x, q == k) for k in range(5)]}
OUT.write_text(json.dumps(res, indent=1))
print("flux AUC", res["ref"]["flux"])
