"""XGBoost confusion matrix (satıra göre normalize). Kullanım: python benchmarks/confusion.py [task]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_task
from src.models import get_models

TASK = sys.argv[1] if len(sys.argv) > 1 else "A2_vpn_7class"
SEED = 0

X, y, _ = load_task(TASK, dedup=True)
le = LabelEncoder()
y_enc = le.fit_transform(y)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y_enc, test_size=0.2, stratify=y_enc, random_state=SEED)

model = get_models(SEED)["XGBoost"]
model.fit(X_tr, y_tr)
pred = model.predict(X_te)

print(classification_report(y_te, pred, target_names=[str(c) for c in le.classes_], digits=3))

cm = confusion_matrix(y_te, pred, normalize="true")
n = len(le.classes_)
size = max(6, 0.6 * n + 2)
fig, ax = plt.subplots(figsize=(size, size))
ConfusionMatrixDisplay(cm, display_labels=le.classes_).plot(
    ax=ax, cmap="Greys", values_format=".2f", colorbar=False)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
ax.set_title(f"XGBoost confusion matrix (row-normalized)\n{TASK}")
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / f"cm_{TASK}.png", dpi=300)