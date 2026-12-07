#!/usr/bin/env bash
# Tüm sonuçları baştan üretir. Kullanım: bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"

python benchmarks/run_benchmark.py                 # 4 model x 4 görev x 10 seed
python benchmarks/stats.py                         # %95 CI + Wilcoxon
python benchmarks/shap_analysis.py A1_vpn_detection
python benchmarks/shap_analysis.py B_14class
python benchmarks/ablation.py                      # feature-group ablation, 5 seed
python benchmarks/confusion.py A2_vpn_7class
python benchmarks/confusion.py A2_nonvpn_7class

echo "Tamam: sonuçlar benchmarks/results, figürler figures klasöründe."