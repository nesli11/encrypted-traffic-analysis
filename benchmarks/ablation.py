"""Feature-group ablation: hangi grup çıkarılınca saldırgan ne kaybeder? Kullanım: python benchmarks/ablation.py [n_seeds]"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import TASKS, load_task
from src.models import get_models

RESULTS = ROOT / "benchmarks" / "results"
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5

GROUPS = {
    "iat": lambda c: "fiat" in c or "biat" in c or "flowiat" in c,
    "active_idle": lambda c: "active" in c or "idle" in c,
    "rate": lambda c: "PerSecond" in c,
    "duration": lambda c: c == "duration",
}

rows = []
for task in TASKS:
    X, y, _ = load_task(task, dedup=True)
    y_enc = LabelEncoder().fit_transform(y)
    cols = list(X.columns)

    # her feature tam olarak bir gruba düşmeli
    group_of = {c: [g for g, f in GROUPS.items() if f(c)] for c in cols}
    bad = {c: v for c, v in group_of.items() if len(v) != 1}
    assert not bad, f"gruplanamayan feature: {bad}"
    group_of = {c: v[0] for c, v in group_of.items()}

    configs = {"all": cols}
    for g in GROUPS:
        configs[f"drop_{g}"] = [c for c in cols if group_of[c] != g]
        configs[f"only_{g}"] = [c for c in cols if group_of[c] == g]

    for seed in range(N_SEEDS):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y_enc, test_size=0.2, stratify=y_enc, random_state=seed)
        for name, use in configs.items():
            model = get_models(seed)["XGBoost"]
            model.fit(X_tr[use], y_tr)
            f1 = f1_score(y_te, model.predict(X_te[use]), average="macro")
            rows.append({"task": task, "config": name, "n_features": len(use),
                         "seed": seed, "macro_f1": f1})
        print(f"{task} seed {seed} tamam")

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "ablation_raw.csv", index=False)
df.groupby(["task", "config"])["macro_f1"].agg(["mean", "std"]).round(4).to_csv(
    RESULTS / "ablation_summary.csv")

order = ["all"] + [f"drop_{g}" for g in GROUPS] + [f"only_{g}" for g in GROUPS]
table = df.groupby(["task", "config"])["macro_f1"].mean().unstack("task").round(3)
print()
print(table.loc[order].to_string())