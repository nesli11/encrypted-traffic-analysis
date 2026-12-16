# Offline user and API guide

![System architecture](architecture.png)

The loader reads 15-second ARFF files. The benchmark compares models on shared splits. The CLI uses a separate trained XGBoost model and its saved column order. Only local files are needed after setup.

## Input layout

Download from [UNB](https://www.unb.ca/cic/datasets/vpn.html). Keep the nested folders:

```text
data/A1/Scenario A1-ARFF/TimeBasedFeatures-Dataset-15s-VPN.arff
data/A2/Scenario A2-ARFF/TimeBasedFeatures-Dataset-15s-NO-VPN.arff
data/A2/Scenario A2-ARFF/TimeBasedFeatures-Dataset-15s-VPN.arff
data/B/Scenario B-ARFF/TimeBasedFeatures-Dataset-15s.arff
```

## CLI

```bash
python -m eta train --task A1_vpn_detection --seed 0
python -m eta predict artifacts/A1_vpn_detection/demo_flows.csv -n 5
python -m eta evaluate --task A1_vpn_detection
```

Training writes model.json, meta.json and demo_flows.csv under artifacts/TASK. Prediction requires the saved feature names and finite numeric values. Extra columns are ignored. The optional --out argument saves predictions. Evaluation uses the labelled demo file. Keep all artifacts local.

## Python functions

- src.data.load_task(task, dedup=True) returns the input table, labels and removal count.
- src.models.get_models(seed) returns four unfitted estimators.
- src.evaluation.evaluate(y_true, y_pred) returns classification metrics.
- eta.validate.validate_flows(df, features) selects and checks fields.

## Docker

From the repository root, build and run the test image:

```bash
docker build -f docker/Dockerfile -t eta-local .
docker run --rm eta-local
```

The image excludes data. To run the main workflow on Linux, mount a local data directory and empty output folders. Use a fresh output location.

```bash
mkdir -p run/results run/figures run/artifacts
docker run --rm -v "$PWD/data:/app/data:ro" -v "$PWD/run/results:/app/benchmarks/results" -v "$PWD/run/figures:/app/figures" -v "$PWD/run/artifacts:/app/artifacts" eta-local bash reproduce.sh
```

This container configuration is separate from the original Windows benchmark. The CI workflow runs tests without private files or dataset downloads.
