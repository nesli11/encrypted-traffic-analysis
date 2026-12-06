"""En iyi model (XGBoost) için global SHAP önemleri. Kullanım: python benchmarks/shap_analysis.py [task]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_task
from src.models import get_models

TASK = sys.argv[1] if len(sys.argv) > 1 else "A1_vpn_detection"
SEED = 0
UNRELIABLE = ("fiat", "biat")  # EDA: isimler değerlerle uyuşmuyor

X, y, _ = load_task(TASK, dedup=True)
y_enc = LabelEncoder().fit_transform(y)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y_enc, test_size=0.2, stratify=y_enc, random_state=SEED)

model = get_models(SEED)["XGBoost"]
model.fit(X_tr, y_tr)
print("macro-F1 (kontrol):", round(f1_score(y_te, model.predict(X_te), average="macro"), 4))

# TreeSHAP: binary -> (n, f+1), multiclass -> (n, sınıf, f+1); son sütun bias
contrib = model.get_booster().predict(xgb.DMatrix(X_te), pred_contribs=True)
margin = model.predict(X_te, output_margin=True)
print("SHAP toplamı = model çıktısı:", np.allclose(contrib.sum(axis=-1), margin, atol=1e-3))

shap_vals = contrib[..., :-1]
importance = np.abs(shap_vals).mean(axis=tuple(range(shap_vals.ndim - 1)))
imp = pd.Series(importance, index=X.columns).sort_values()

out_csv = ROOT / "benchmarks" / "results" / f"shap_{TASK}.csv"
imp.sort_values(ascending=False).to_csv(out_csv, header=["mean_abs_shap"])

labels = [f"{c} *" if any(u in c for u in UNRELIABLE) else c for c in imp.index]
fig, ax = plt.subplots(figsize=(6, 7))
ax.barh(labels, imp.values, color="0.35")
ax.set_xlabel("mean |SHAP value|")
ax.set_title(f"XGBoost feature importance — {TASK}")
fig.text(0.01, 0.01, "* column name may not match values (see EDA)", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / f"shap_{TASK}.png", dpi=300)

print(imp.sort_values(ascending=False).head(10).round(4).to_string())