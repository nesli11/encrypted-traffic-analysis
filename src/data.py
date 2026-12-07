from pathlib import Path
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABEL = "class1"

TASKS = {
    "A1_vpn_detection": DATA / "A1" / "Scenario A1-ARFF" / "TimeBasedFeatures-Dataset-15s-VPN.arff",
    "A2_nonvpn_7class": DATA / "A2" / "Scenario A2-ARFF" / "TimeBasedFeatures-Dataset-15s-NO-VPN.arff",
    "A2_vpn_7class":    DATA / "A2" / "Scenario A2-ARFF" / "TimeBasedFeatures-Dataset-15s-VPN.arff",
    "B_14class":        DATA / "B" / "Scenario B-ARFF" / "TimeBasedFeatures-Dataset-15s.arff",
}


def load_table(path):
    path = Path(path)
    if path.suffix.lower() == ".arff":
        data, _ = arff.loadarff(path)
        df = pd.DataFrame(data)
        for c in df.select_dtypes(include="object").columns:
            df[c] = df[c].str.decode("utf-8")
    else:
        df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def load_task(task, dedup=False):
    """Bir görevin verisini yükler. dedup=True ise birebir aynı satırları çıkarır."""
    df = load_table(TASKS[task])
    n_before = len(df)
    if dedup:
        df = df.drop_duplicates()
    X = df.drop(columns=LABEL)
    y = df[LABEL]
    return X, y, n_before - len(df)