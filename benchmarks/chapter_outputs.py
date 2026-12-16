"""Generate the chapter's figures and numerical tables from saved results."""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

R = Path(__file__).resolve().parent / "results"
out = R.parent.parent / "chapter_outputs"
out.mkdir(exist_ok=True)
raw = pd.read_csv(R / "raw.csv")
ci = pd.read_csv(R / "stats_ci.csv")
ab = pd.read_csv(R / "ablation_summary.csv")
ar = pd.read_csv(R / "ablation_raw.csv")
wt = pd.read_csv(R / "stats_wilcoxon.csv")
th = pd.read_csv(R / "cli_thresholds_A1_vpn_detection.csv")
assert len(raw) == 320 and len(ar) == 180
for r in ci.itertuples():
    v = raw.query("task==@r.task and data==@r.data and model==@r.model").macro_f1
    assert len(v) == 10 and round(v.mean(), 4) == r.mean and round(v.std(), 4) == r.std
for r in wt.itertuples():
    v = raw.query("task==@r.task and data==@r.data").pivot(
        index="seed", columns="model", values="macro_f1"
    )
    assert round(stats.wilcoxon(v.XGBoost, v.RandomForest).pvalue, 4) == r.p_value
for r in ab.itertuples():
    v = ar.query("task==@r.task and config==@r.config").macro_f1
    assert len(v) == 5 and round(v.mean(), 4) == r.mean
assert all(th.FP + th.FN == th.errors_decided) and all(
    th.n_decided + th.n_uncertain == 3608
)
print("Verified benchmark, Wilcoxon, ablation and CLI counts")
tasks = list(ci.task.unique())
labels = ["A1", "A2 non-VPN", "A2 VPN", "B"]
mods = ["DecisionTree", "KNN", "RandomForest", "XGBoost"]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def save(f, n):
    f.savefig(out / (n + ".png"), dpi=410, facecolor="white")
    plt.close(f)


f, ax = plt.subplots(figsize=(5.22, 3.43))
f.subplots_adjust(0, 0, 1, 1)
ax.axis("off")
ax.set(xlim=(0, 100), ylim=(0, 100))


def box(x, y, w, h, v):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=0.9))
    ax.text(x + w / 2, y + h / 2, v, ha="center", va="center", fontsize=8.9)


def arrow(x, y, u, v):
    ax.annotate(
        "",
        (u, v),
        (x, y),
        arrowprops={
            "arrowstyle": "->",
            "lw": 1,
            "color": "k",
            "shrinkA": 0,
            "shrinkB": 1,
        },
    )


box(17, 85, 66, 13, "ISCXVPN2016: four labelled ARFF files")
box(17, 62, 66, 14, "Load rows, select data version, split by class ratio")
arrow(50, 85, 50, 76)
for x, title, desc in [
    (1, "Research path", "Four models and held-out scores"),
    (52, "Offline tool", "XGBoost model and column list"),
]:
    c = x + 23.5
    arrow(c, 62, c, 50)
    box(x, 33, 47, 17, title + "\n" + desc)
    arrow(c, 33, c, 20)
box(1, 2, 47, 18, "Score tables, SHAP values\nand feature removal tests")
box(52, 2, 47, 18, "Validated CSV input, prediction,\nexplanation and review flag")
save(f, "architecture")
f, a = plt.subplots(figsize=(5.2, 2.64))
f.subplots_adjust(0.26, 0.18, 0.96, 0.79)
for j, m in enumerate(mods):
    q = ci[(ci.data == "dedup") & (ci.model == m)].set_index("task").loc[tasks]
    a.errorbar(
        q["mean"],
        np.arange(4) + (j - 1.5) * 0.174,
        xerr=q["std"],
        ls="none",
        ecolor="black",
        marker=["o", "s", "^", "D"][j],
        mfc="white" if j < 2 else "black",
        mec="black",
        ms=4.7,
        capsize=1.7,
        label=["Tree", "KNN", "Forest", "XGBoost"][j],
    )
a.set_yticks(range(4), labels)
a.set_ylim(3.58, -0.58)
a.set_xlim(0.675, 0.97)
a.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
a.grid(axis="x", c=".85", lw=0.6)
a.spines[["right", "top", "left"]].set_visible(False)
a.tick_params(axis="y", length=0)
f.legend(
    ncol=4, loc="upper center", frameon=False, columnspacing=0.9, handletextpad=0.2
)
save(f, "bench")
f, a = plt.subplots(figsize=(5.2, 2.6))
f.subplots_adjust(0.24, 0.22, 0.97, 0.8)
for j, (k, name) in enumerate(
    [("all", "All features"), ("only_iat", "IAT only"), ("drop_iat", "Without IAT")]
):
    vals = ab[ab.config == k].set_index("task").loc[tasks]["mean"]
    a.barh(
        np.arange(4) + (j - 1) * 0.24,
        vals,
        0.22,
        label=name,
        color=[".17", ".60", "white"][j],
        hatch=["", "", "///"][j],
        edgecolor="black",
        lw=0.6,
    )
a.set_yticks(range(4), labels)
a.invert_yaxis()
a.set_xlim(0, 1)
a.spines[["right", "top"]].set_visible(False)
a.set_xlabel("Mean macro-F1")
f.legend(ncol=3, loc="upper center", frameon=False)
save(f, "ablat")

wide = ci[ci.data == "dedup"].copy()
wide["score"] = [f"{r.mean:.4f} ± {r.std:.4f}" for r in wide.itertuples()]
tab = wide.pivot(index="model", columns="task", values="score").loc[mods, tasks]
tab.columns = labels
tab.to_csv(out / "Table_X6.csv", encoding="utf-8-sig")
t = th.copy()
t["coverage"] = t.coverage.map(lambda x: f"{100 * x:.2f}%")
t["macro_f1_decided"] = t.macro_f1_decided.map(lambda x: f"{x:.4f}")
t[
    [
        "threshold",
        "coverage",
        "n_decided",
        "n_uncertain",
        "FP",
        "FN",
        "macro_f1_decided",
    ]
].to_csv(out / "Table_X6a.csv", index=False)
wt.to_csv(out / "Table_X6b.csv", index=False)
print("Saved figures and tables in", out)
