"""eta: sifreli trafik akislari icin offline analiz araci."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.data import TASKS, load_task, load_table
from src.models import get_models
from eta.validate import validate_flows
from eta.risk import risk_message

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def cmd_train(args):
    X, y, n_removed = load_task(args.task, dedup=True)
    classes = sorted(y.unique())
    y_int = y.map({c: i for i, c in enumerate(classes)})
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_int, test_size=0.3, stratify=y_int, random_state=args.seed
    )
    model = get_models(args.seed)["XGBoost"]
    model.fit(X_tr, y_tr)

    out = ART / args.task
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(out / "model.json")
    meta = {
        "task": args.task,
        "seed": args.seed,
        "features": list(X.columns),
        "classes": classes,
        "n_train": len(X_tr),
        "n_removed_duplicates": int(n_removed),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    demo = X_te.copy()
    demo["true_label"] = [classes[i] for i in y_te]
    demo.to_csv(out / "demo_flows.csv", index=False)
    print(f"Model kaydedildi: {out}")
    print(f"Siniflar: {classes}")
    print(f"train={len(X_tr)}  demo(test)={len(demo)}")


def load_model(task):
    out = ART / task
    if not (out / "model.json").exists():
        raise FileNotFoundError(f"Model yok, once calistir: python -m eta train --task {task}")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(out / "model.json")
    return model, meta


def top_features(model, X, pred, k=3):
    """Her akis icin tahmin edilen sinifi en cok destekleyen k ozellik (SHAP)."""
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    if contrib.ndim == 2:                       # ikili siniflandirma: pozitif sinif (1) icin
        sign = np.where(pred == 1, 1.0, -1.0)[:, None]
        c = contrib[:, :-1] * sign
    else:                                       # cok sinifli: tahmin edilen sinifin satiri
        c = contrib[np.arange(len(pred)), pred, :-1]
    names = np.array(X.columns)
    return [", ".join(names[np.argsort(-row)[:k]]) for row in c]


def cmd_predict(args):
    model, meta = load_model(args.task)
    df = load_table(args.csv)
    X = validate_flows(df, meta["features"])
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    labels = [meta["classes"][i] for i in pred]

    res = pd.DataFrame({
        "prediction": labels,
        "confidence": conf.round(3),
        "top_features": top_features(model, X, pred),
        "alert": [risk_message(l, c) for l, c in zip(labels, conf)],
    })
    if "true_label" in df.columns:
        res.insert(0, "true_label", df["true_label"].values)

    for i, r in res.head(args.n).iterrows():
        truth = f"  (gercek: {r.true_label})" if "true_label" in res else ""
        print(f"[{i}] tahmin={r.prediction}  guven={r.confidence:.3f}{truth}")
        print(f"    en etkili ozellikler: {r.top_features}")
        print(f"    {r.alert}")

    print(f"\nToplam {len(res)} akis:")
    print(res["prediction"].value_counts().to_string())
    print(f"BELIRSIZ (dusuk guven): {res.alert.str.startswith('BELIRSIZ').sum()}")
    if args.out:
        res.to_csv(args.out, index=False)
        print(f"Tum sonuclar kaydedildi: {args.out}")


def cmd_evaluate(args):
    """Farkli guven esiklerinde coverage, FP, FN ve macro-F1."""
    model, meta = load_model(args.task)
    df = load_table(ART / args.task / "demo_flows.csv")
    X = validate_flows(df, meta["features"])
    classes = meta["classes"]
    y_true = df["true_label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)

    rows = []
    for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]:
        keep = conf >= t
        yt, yp = y_true[keep], pred[keep]
        row = {
            "threshold": t,
            "coverage": keep.mean(),
            "n_decided": int(keep.sum()),
            "errors_decided": int((yt != yp).sum()),
            "macro_f1_decided": f1_score(yt, yp, average="macro"),
            "errors_in_uncertain": int((y_true[~keep] != pred[~keep]).sum()),
            "n_uncertain": int((~keep).sum()),
        }
        if len(classes) == 2:                     # pozitif sinif = index 1 (VPN)
            row["FP"] = int(((yp == 1) & (yt == 0)).sum())
            row["FN"] = int(((yp == 0) & (yt == 1)).sum())
        rows.append(row)

    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    path = ROOT / "benchmarks" / "results" / f"cli_thresholds_{args.task}.csv"
    res.to_csv(path, index=False)
    print(f"\nKaydedildi: {path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="eta", description="Encrypted traffic flow analyzer (offline)")
    sub = p.add_subparsers(dest="cmd", required=True)
    tasks = list(TASKS)

    t = sub.add_parser("train", help="XGBoost modelini egit ve kaydet")
    t.add_argument("--task", default="A1_vpn_detection", choices=tasks)
    t.add_argument("--seed", type=int, default=0)

    pr = sub.add_parser("predict", help="CSV'deki akislari siniflandir")
    pr.add_argument("csv")
    pr.add_argument("--task", default="A1_vpn_detection", choices=tasks)
    pr.add_argument("-n", type=int, default=5, help="ekranda gosterilecek akis sayisi")
    pr.add_argument("--out", help="tum sonuclari CSV olarak kaydet")

    ev = sub.add_parser("evaluate", help="guven esiklerine gore FP/FN analizi (demo test seti)")
    ev.add_argument("--task", default="A1_vpn_detection", choices=tasks)

    args = p.parse_args(argv)
    cmds = {"train": cmd_train, "predict": cmd_predict, "evaluate": cmd_evaluate}
    try:
        cmds[args.cmd](args)
    except (ValueError, FileNotFoundError) as e:
        print(f"HATA: {e}", file=sys.stderr)
        sys.exit(1)
