"""raw.csv'den %95 güven aralığı ve Wilcoxon testi hesaplar."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(__file__).resolve().parent / "results"
METRIC = "macro_f1"

df = pd.read_csv(RESULTS / "raw.csv")

# 1) mean, std ve %95 güven aralığı (t dağılımı, n=10)
ci_rows = []
for (task, data, model), g in df.groupby(["task", "data", "model"]):
    x = g[METRIC].to_numpy()
    n = len(x)
    mean, std = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)
    ci_rows.append({"task": task, "data": data, "model": model, "n": n,
                    "mean": round(mean, 4), "std": round(std, 4),
                    "ci_low": round(mean - half, 4), "ci_high": round(mean + half, 4)})
ci = pd.DataFrame(ci_rows)
ci.to_csv(RESULTS / "stats_ci.csv", index=False)

# 2) Wilcoxon: XGBoost vs RandomForest, seed'e göre eşleştirilmiş
w_rows = []
for (task, data), g in df.groupby(["task", "data"]):
    p = g.pivot(index="seed", columns="model", values=METRIC)
    diff = p["XGBoost"] - p["RandomForest"]
    res = stats.wilcoxon(p["XGBoost"], p["RandomForest"])
    w_rows.append({"task": task, "data": data,
                   "mean_diff": round(diff.mean(), 4),
                   "xgb_wins": int((diff > 0).sum()), "n": len(diff),
                   "p_value": round(res.pvalue, 4)})
w = pd.DataFrame(w_rows)
w.to_csv(RESULTS / "stats_wilcoxon.csv", index=False)

print(ci.to_string(index=False))
print()
print(w.to_string(index=False))