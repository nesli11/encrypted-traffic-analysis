import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data import TASKS, load_task
from src.models import get_models
from src.evaluation import evaluate

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SEEDS = list(range(N_SEEDS))
OUT = ROOT / "benchmarks" / "results"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for task in TASKS:
    for dedup in [False, True]:
        X, y, removed = load_task(task, dedup=dedup)
        y_enc = LabelEncoder().fit_transform(y)  # XGBoost sayısal etiket ister
        print(f"\n{task} | {'dedup' if dedup else 'raw'} | {len(X)} flow | {removed} duplicate çıkarıldı")

        for seed in SEEDS:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y_enc, test_size=0.2, stratify=y_enc, random_state=seed)

            for name, model in get_models(seed).items():
                t0 = time.perf_counter()
                model.fit(X_tr, y_tr)
                fit_s = time.perf_counter() - t0

                t0 = time.perf_counter()
                pred = model.predict(X_te)
                pred_s = time.perf_counter() - t0

                res = evaluate(y_te, pred)
                res.update(task=task, data="dedup" if dedup else "raw", seed=seed,
                           model=name, fit_s=fit_s,
                           predict_ms_per_flow=1000 * pred_s / len(X_te))
                rows.append(res)
            print(f"  seed {seed} tamam")

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "raw.csv", index=False)

metrics = ["macro_precision", "macro_f1", "mcc", "accuracy", "fit_s", "predict_ms_per_flow"]
summary = raw.groupby(["task", "data", "model"])[metrics].agg(["mean", "std"]).round(3)
summary.to_csv(OUT / "summary.csv")
print(summary)