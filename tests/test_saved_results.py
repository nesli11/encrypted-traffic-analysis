"""Integration checks on published aggregate results; no training data needed."""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


def test_reported_scores_match_saved_runs():
    runs = pd.read_csv(RESULTS / "raw.csv")
    keys = ["task", "data", "model"]
    assert len(runs) == 320
    assert not runs.duplicated(keys + ["seed"]).any()
    grouped = runs.groupby(keys).macro_f1.agg(["mean", "std", "count"])
    assert len(grouped) == 32 and (grouped["count"] == 10).all()
    saved = pd.read_csv(RESULTS / "stats_ci.csv").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(grouped[["mean", "std"]].round(4),
                                  saved[["mean", "std"]])


def test_cli_counts_reconcile():
    rows = pd.read_csv(RESULTS / "cli_thresholds_A1_vpn_detection.csv")
    assert (rows.n_decided + rows.n_uncertain == 3608).all()
    assert (rows.FP + rows.FN == rows.errors_decided).all()
    assert (rows.errors_decided + rows.errors_in_uncertain == 257).all()
