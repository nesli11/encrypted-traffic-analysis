import numpy as np
import pandas as pd
import pytest

from eta.validate import validate_flows
from eta.risk import risk_message, LOW_CONF

FEATURES = ["duration", "flowBytesPerSecond"]


def make_df(**overrides):
    df = pd.DataFrame({"duration": [1.0, 2.0], "flowBytesPerSecond": [10.0, 20.0]})
    for col, val in overrides.items():
        df[col] = val
    return df


def test_valid_input_passes():
    X = validate_flows(make_df(), FEATURES)
    assert list(X.columns) == FEATURES
    assert len(X) == 2


def test_extra_columns_are_ignored():
    X = validate_flows(make_df(true_label=["VPN", "Non-VPN"]), FEATURES)
    assert "true_label" not in X.columns


def test_missing_column_rejected():
    df = make_df().drop(columns="duration")
    with pytest.raises(ValueError, match="Eksik"):
        validate_flows(df, FEATURES)


def test_non_numeric_value_rejected():
    df = make_df(duration=["1.0", "abc"])
    with pytest.raises(ValueError, match="sayisal olmayan"):
        validate_flows(df, FEATURES)


def test_empty_value_rejected():
    df = make_df(duration=[1.0, np.nan])
    with pytest.raises(ValueError):
        validate_flows(df, FEATURES)


def test_inf_rejected():
    df = make_df(flowBytesPerSecond=[10.0, np.inf])
    with pytest.raises(ValueError, match="inf"):
        validate_flows(df, FEATURES)


def test_low_confidence_is_uncertain():
    assert risk_message("VPN", LOW_CONF - 0.01).startswith("BELIRSIZ")


def test_vpn_alert():
    assert risk_message("VPN", 0.99).startswith("UYARI: VPN")


def test_nonvpn_is_info():
    assert risk_message("Non-VPN", 0.99).startswith("BILGI")
