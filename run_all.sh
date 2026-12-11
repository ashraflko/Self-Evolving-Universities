#!/usr/bin/env bash
# Regenerates data, tuning, results, tables and figures (about 45 minutes on 2 cores).
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests
cd scripts
python 00_generate_data.py
python 01_tune.py
python 02_prediction.py --tune
python 02_prediction.py
python 03_closed_loop.py
python 04_robustness.py
python 05_scaling.py
python 06_analysis.py
python 07_figures.py
