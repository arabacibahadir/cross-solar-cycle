"""Why the TSS is low in the highest flux quintile: hit rate, false-alarm rate and ROC-AUC per quintile of total flux.

Uses the cycle-25 test predictions of the deterministic models refit locally (B1, B8). Writes data/flux_quintile_rates.json.
Usage: python flux_quintile_rates.py RUNS_ROOT
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EVAL = Path(sys.argv[1])
out = {}
for model in ("B1", "B8"):
    run = EVAL / "runs" / f"{model}_s0"
    thr = json.loads((run / "final.json").read_text())
    thr = thr.get("threshold", thr.get("val_threshold"))
    df = pd.read_csv(run / "predictions_test.csv")
    y, p, s = df.label_rank.to_numpy() >= 2, df.prob.to_numpy() >= thr, df.prob.to_numpy()
    q = pd.qcut(df.total_unsigned_flux, 5, labels=False).to_numpy()
    rows = []
    for k in range(5):
        m = q == k
        best = max(float((s[m] >= t)[y[m]].mean() - (s[m] >= t)[~y[m]].mean()) for t in np.quantile(s[m], np.linspace(0.01, 0.99, 99)))
        rows.append({"n": int(m.sum()), "rate": float(y[m].mean()), "pod": float(p[m][y[m]].mean()),
                     "pofd": float(p[m][~y[m]].mean()), "alarm": float(p[m].mean()),
                     "tss": float(p[m][y[m]].mean() - p[m][~y[m]].mean()), "roc": float(roc_auc_score(y[m], s[m])),
                     "tss_best": best})
    out[model] = {"threshold": thr, "overall_tss": float(p[y].mean() - p[~y].mean()), "n": len(df), "quintiles": rows}
    print(model, "thr", round(thr, 4), "overall", round(out[model]["overall_tss"], 4), "n", len(df))
    print(pd.DataFrame(rows).round(3).to_string())
(Path(__file__).resolve().parent / "data" / "flux_quintile_rates.json").write_text(json.dumps(out, indent=1))
