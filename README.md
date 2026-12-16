# AI-Driven Encrypted Network Traffic Analysis

CENG374 project by Neslihan Sandıkcı, Gazi University. This offline study predicts VPN status and broad activity labels from 23 numerical flow features. It does not decrypt content, inspect live traffic or identify attacks.

![Offline analysis and prediction paths](docs/architecture.png)

## Setup

Use Python 3.11 and Bash (Git Bash on Windows). From the project root:

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# On Linux use: source .venv/bin/activate
python -m pip install -r docker/requirements.txt
python -m pytest -q
```

The root requirements.txt records the original Windows environment. The smaller dependency list is for the scripts and tests, not the Jupyter notebook. Consult [the guide](docs/guide.md) for data setup, CLI options and container instructions.

## Verify the chapter without retraining

Run `python benchmarks/chapter_outputs.py` from the project root after setup. It checks stored scores and produces Figures X.1 to X.3 and Tables X.6, X.6a and X.6b in chapter_outputs/. It does not need the ARFF archives. These are checks on existing results, not new measurements.

The benchmark results come from commit fb33ac9. The additional tests and chapter-output script verify the saved results without changing the training code.

## Run

Download the A1, A2 and B ARFF archives from [UNB](https://www.unb.ca/cic/datasets/vpn.html) and extract as described in [data/README.md](data/README.md). Then run:

```bash
bash reproduce.sh
python -m eta predict artifacts/A1_vpn_detection/demo_flows.csv -n 5
```

The script regenerates the main benchmark, statistical summaries, SHAP, ablations, A2 confusion matrices, A1 CLI evaluation and tests. It overwrites generated outputs. Run in a clean working copy. The exploratory notebook and report layout are separate.

## Results

Mean macro-F1 ± sample SD, deduplicated ISCXVPN2016, ten stratified 80/20 splits, seeds 0 to 9. Each model shares the same partitions within a task and data version.

|Task|Decision tree|1-NN|Random Forest|XGBoost|
|---|---:|---:|---:|---:|
|A1|0.8927 ± 0.0046|0.8482 ± 0.0044|0.9253 ± 0.0037|0.9310 ± 0.0041|
|A2 non-VPN|0.8722 ± 0.0107|0.8088 ± 0.0136|0.9120 ± 0.0065|0.9329 ± 0.0078|
|A2 VPN|0.8171 ± 0.0101|0.7939 ± 0.0091|0.8625 ± 0.0078|0.8797 ± 0.0066|
|B|0.7646 ± 0.0091|0.7044 ± 0.0098|0.8262 ± 0.0059|0.8493 ± 0.0059|

[Recorded outputs](benchmarks/results/) include 320 benchmark records and 180 feature-group experiments. In the separate five-seed A1 ablation, removing IAT reduced macro-F1 from 0.9313 to 0.8591. At 0.70 the A1 CLI deferred 293 of 3,608 rows. Of 3,315 decisions, 78 were false positives and 59 false negatives.

Exact row removal does not separate sessions. Some timing column names may not match the underlying values. No live-network generalisation, calibrated confidence or tested privacy defence is claimed. See [threat model](docs/threat_model.md).

## Citation and licence

Software: N. Sandıkcı, “AI-Driven Encrypted Network Traffic Analysis,” [GitHub repository](https://github.com/nesli11/encrypted-traffic-analysis). Cite the commit used. See [CITATION.cff](CITATION.cff).

Dataset: G. Draper-Gil et al., “Characterization of Encrypted and VPN Traffic Using Time-Related Features,” ICISSP, 2016, pp. 407–414. [Paper](https://www.scitepress.org/Papers/2016/57407/pdf/index.html).

[MIT](LICENSE) covers project code only. The dataset is distributed separately by UNB. Use authorised data only. AI assistance contributed to code and documentation; the student ran the experiments.
