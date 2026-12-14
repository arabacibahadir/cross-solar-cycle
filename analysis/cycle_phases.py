"""Split the 2017-2021 skill by cycle phase and compare hit and false-alarm rates with the cycle-25 test set.

Solar cycle 25 began in December 2019, so 2017-2019 is the decline of cycle 24 and 2020-2021 the rise of cycle 25.
Writes data/cycle_phases.json. Usage: python cycle_phases.py RUNS_ROOT_2017_2021 RUNS_ROOT_CYCLE25
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN, MAIN = Path(sys.argv[1]), Path(sys.argv[2])
RNG = np.random.default_rng(0)


def score(df, thr):
    y, p = df.label_rank.to_numpy() >= 2, df.prob.to_numpy() >= thr
    harps = df.harpnum.unique()
    groups = {h: np.flatnonzero(df.harpnum.to_numpy() == h) for h in harps}
    boot = []
    for _ in range(1000):
        i = np.concatenate([groups[h] for h in RNG.choice(harps, len(harps))])
        if y[i].any():
            boot.append(p[i][y[i]].mean() - p[i][~y[i]].mean())
    return {"n": len(df), "harps": len(harps), "pos": int(y.sum()), "pos_harps": int(df[y].harpnum.nunique()),
            "pod": float(p[y].mean()), "pofd": float(p[~y].mean()), "tss": float(p[y].mean() - p[~y].mean()),
            "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
            "median_flux_neg": float(df.total_unsigned_flux[~y].median())}


out = {}
for model in ("B1", "B8"):
    thr = json.loads((MIN / "runs" / f"{model}_s0" / "final.json").read_text())["threshold"]
    new = pd.read_csv(MIN / "runs" / f"{model}_s0" / "predictions_test.csv")
    year = new.t_rec.str[:4].astype(int)
    out[model] = {"decline_2017_2019": score(new[year <= 2019], thr), "rise_2020_2021": score(new[year >= 2020], thr),
                  "all_2017_2021": score(new, thr),
                  "cycle25_2022_2025": score(pd.read_csv(MAIN / "runs" / f"{model}_s0" / "predictions_test.csv"), thr)}
    print(model)
    print(pd.DataFrame(out[model]).T.round(3).to_string())
(Path(__file__).resolve().parent / "data" / "cycle_phases.json").write_text(json.dumps(out, indent=1))
