"""Girdi CSV'sinin modele verilmeden once kontrol edilmesi."""
import numpy as np
import pandas as pd


def validate_flows(df, features):
    """Gerekli sutunlari kontrol eder, sayiya cevirir; sorun varsa ValueError verir."""
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Eksik sutunlar: {missing}")

    X = df[features].apply(pd.to_numeric, errors="coerce")
    bad = X.isna().any(axis=1)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} satirda bos veya sayisal olmayan deger var "
            f"(ilk hatali satir: {int(bad.idxmax())})"
        )
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Girdide sonsuz (inf) deger var")
    return X
