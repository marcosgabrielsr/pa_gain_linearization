"""
Runs run_pa and run_dpd on test_input.csv and saves u, y_hat, y_pa and the metrics with/without DPD
(NMSE, EVM, ACEPR against G·x) to a .mat, so the MATLAB cascade (matlab/main.m) can be checked against
PyTorch. Also saves the 256-QAM EVM with/without DPD (whole record, blocks after the training, as in
dpd_lstm.ipynb). Uses the weights and scalers of results/models/{pa,dpd}.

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
from metrics.metrics import NMSE, EVM, ACEPR
from metrics.evm_256qam import avaliar_evm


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


def read_complex(path):
    iq = pd.read_csv(path).to_numpy()
    return iq[:, 0] + 1j * iq[:, 1]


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

    x = read_complex(args.input)

    u, y_hat = run_dpd(dpd, pa, x, wd, wp, scaler_x, scaler_y, device)
    with torch.no_grad():
        y_pa = run_pa(pa, x, wp, scaler_x, scaler_y, device)

    # Metrics against G·x, aligned with x[wd+wp-2:] (same as dpd_lstm.ipynb)
    g = json.load(open(args.models / "pa" / "linear_gain.json"))
    spec = json.load(open(args.input.parent / "spec.json"))
    target = (g["gi"] + 1j * g["gq"]) * x[wd + wp - 2:]
    acepr = ACEPR(spec["input_signal_fs"], spec["bw_main_ch"])
    metrics = {}
    for name, y in (("nodpd", y_pa[wd - 1:]), ("dpd", y_hat)):
        metrics[f"nmse_{name}"] = NMSE().compute(target, y)
        metrics[f"evm_{name}"] = EVM().compute(target, y)
        metrics[f"acepr_{name}"] = acepr.compute(target, y)

    # 256-QAM EVM: whole record (train + val + test), zeros before the start, only blocks after the training
    x_all = np.concatenate([read_complex(args.input.parent / f"{p}_input.csv") for p in ("train", "val", "test")])
    n_train = len(read_complex(args.input.parent / "train_input.csv"))
    pad = lambda z, k: np.concatenate([np.zeros(k, complex), z])
    with torch.no_grad():
        y_all = {"nodpd": run_pa(pa, pad(x_all, wp - 1), wp, scaler_x, scaler_y, device),
                 "dpd": run_dpd(dpd, pa, pad(x_all, wd + wp - 2), wd, wp, scaler_x, scaler_y, device)[1]}
    for name, y in y_all.items():
        r = avaliar_evm(x_all, y, faixa=(n_train, len(x_all)), plotar=False)
        metrics[f"qam_{name}_grid"] = r["evm_grade_pct"]
        metrics[f"qam_{name}_input"] = r["evm_entrada_pct"]
        metrics[f"qam_{name}_floor"] = r["evm_entrada_vs_grade_pct"]
        metrics[f"qam_{name}_blocks"] = r["blocos"]

    for k, v in metrics.items():
        print(f"{k:18s} = {v:8.3f}")

    # Column vectors, as in main.m. Alignment: u(k) <-> x(k+wd-1), y_hat(k) <-> x(k+wd+wp-2), y_pa(k) <-> x(k+wp-1)
    col = lambda z: np.asarray(z).reshape(-1, 1)
    savemat(args.out, {"x": col(x), "u": col(u), "y_hat": col(y_hat), "y_pa": col(y_pa),
                       "wd": wd, "wp": wp, **metrics})
    print(f"u {u.shape}, y_hat {y_hat.shape}, y_pa {y_pa.shape} -> {args.out}")


if __name__ == "__main__":
    main()
