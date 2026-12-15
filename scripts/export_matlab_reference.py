"""
Runs run_pa and run_dpd on test_input.csv and saves u, y_hat and y_pa to a .mat, so the MATLAB cascade
(matlab/main.m) can be checked against PyTorch. Uses the weights and scalers of results/models/{pa,dpd}.

Usage (at the project root):
    python scripts/export_matlab_reference.py
    python scripts/export_matlab_reference.py --out results/models/python_reference.mat
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import savemat
from sklearn.preprocessing import StandardScaler

from pa_model import DATA_RAW, RESULTS
from lstm import PaLSTM
from dpd import DpdLSTM, run_pa, run_dpd


def load_scalers(path):
    # scalers.json -> (scaler_x, scaler_y) usable by run_pa / run_dpd
    s = json.load(open(path))
    out = []
    for name in ("scaler_x", "scaler_y"):
        sc = StandardScaler()
        sc.mean_ = np.array(s[name]["mean"])
        sc.scale_ = np.array(s[name]["scale"])
        sc.var_ = sc.scale_ ** 2
        sc.n_features_in_ = 2
        out.append(sc)
    return int(s["ws"]), *out


def load_lstm(model_dir):
    # PaLSTM with the weights of best_model.pt2 and the architecture of best_params.json
    p = json.load(open(model_dir / "best_params.json"))["params"]
    net = PaLSTM(2, p["hs"], p["nl"], dropout=0.0)
    net.load_state_dict(torch.export.load(model_dir / "best_model.pt2").state_dict)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=RESULTS / "models")
    ap.add_argument("--input", type=Path, default=DATA_RAW / "APA_200MHz" / "test_input.csv")
    ap.add_argument("--out", type=Path, default=RESULTS / "models" / "python_reference.mat")
    args = ap.parse_args()

    device = torch.device("cpu")
    wp, scaler_x, scaler_y = load_scalers(args.models / "pa" / "scalers.json")
    wd, dpd_scaler_x, _ = load_scalers(args.models / "dpd" / "scalers.json")
    assert np.allclose(scaler_x.mean_, dpd_scaler_x.mean_) and np.allclose(scaler_x.scale_, dpd_scaler_x.scale_)

    pa = load_lstm(args.models / "pa")
    f = load_lstm(args.models / "dpd")
    dpd = DpdLSTM(f.hidden_size, f.num_layers)
    dpd.f = f
    dpd.eval()

    iq = pd.read_csv(args.input).to_numpy()
    x = iq[:, 0] + 1j * iq[:, 1]

    u, y_hat = run_dpd(dpd, pa, x, wd, wp, scaler_x, scaler_y, device)
    with torch.no_grad():
        y_pa = run_pa(pa, x, wp, scaler_x, scaler_y, device)

    # Column vectors, as in main.m. Alignment: u(k) <-> x(k+wd-1), y_hat(k) <-> x(k+wd+wp-2), y_pa(k) <-> x(k+wp-1)
    col = lambda z: np.asarray(z).reshape(-1, 1)
    savemat(args.out, {"x": col(x), "u": col(u), "y_hat": col(y_hat), "y_pa": col(y_pa),
                       "wd": wd, "wp": wp})
    print(f"u {u.shape}, y_hat {y_hat.shape}, y_pa {y_pa.shape} -> {args.out}")


if __name__ == "__main__":
    main()
