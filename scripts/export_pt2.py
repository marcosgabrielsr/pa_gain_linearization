"""
Exports the best PA LSTM and DPD models to best_model.pt2 + scalers.json (MATLAB), from results trained
before the export existed. See docs/codigo/results_storage.md.

Usage (at the project root):
    python scripts/export_pt2.py
    python scripts/export_pt2.py --run-dir results/APA_200MHz
"""

import argparse
from pathlib import Path

from pa_model import RESULTS
from lstm import PaLSTM, ResultsStorage
from dpd import DpdLSTM

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", type=Path, default=RESULTS / "APA_200MHz")
args = ap.parse_args()

pa = ResultsStorage(args.run_dir).export_best(lambda p: PaLSTM(2, p["hs"], p["nl"], p["dr"]))
print(f"PA LSTM -> {pa}")

dpd = ResultsStorage(args.run_dir / "dpd", key_metric="val_nmse").export_best(
    lambda p: DpdLSTM(p["hs"], p["nl"], p["dr"]))
print(f"DPD     -> {dpd}")
