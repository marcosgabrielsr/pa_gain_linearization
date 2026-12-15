"""Block diagrams of the trained LSTMs (PA model and DPD), with the number of parameters of each block."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

from lstm.lstm import count_parameters

BOX_W, BOX_H, GAP = 2.0, 1.3, 0.8
COLOR_IO = "#e8eef7"
COLOR_LSTM_BLOCK = "#fde3c8"
COLOR_FC = "#d9efd9"


def _box(ax, x, text, color):
    ax.add_patch(FancyBboxPatch((x, -BOX_H / 2), BOX_W, BOX_H, boxstyle="round,pad=0.05",
                                fc=color, ec="k", lw=1.2))
    ax.text(x + BOX_W / 2, 0, text, ha="center", va="center", fontsize=10)
    return x + BOX_W


def _arrow(ax, x0, x1, label=None, y=0.0):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="k"))
    if label:
        ax.text((x0 + x1) / 2, y + 0.12, label, ha="center", va="bottom", fontsize=9)


def _draw(lstm_model, window, in_text, out_text, residual, title):
    counts = count_parameters(lstm_model)
    hs, nl = lstm_model.hidden_size, lstm_model.num_layers
    n_input = lstm_model.lstm.input_size

    n_boxes = nl + 3
    width = n_boxes * BOX_W + (n_boxes - 1) * GAP + (GAP + 0.8 if residual else 0)
    fig, ax = plt.subplots(figsize=(1.5 * width, 3.6))

    x = _box(ax, 0, in_text, COLOR_IO)
    x_in_end = x
    size = f"({window}×{n_input})"
    for k in range(nl):
        dropout = f"\ndropout {lstm_model.lstm.dropout:g}" if lstm_model.lstm.dropout and k < nl - 1 else ""
        _arrow(ax, x, x + GAP, size)
        x = _box(ax, x + GAP, f"LSTM layer {k + 1}\n{hs} units\n{counts[f'lstm.l{k}']:,} params{dropout}",
                 COLOR_LSTM_BLOCK)
        size = f"({window}×{hs})"

    # Only the hidden state of the last instant goes to the linear layer
    _arrow(ax, x, x + GAP, f"h[n] ({hs})")
    x = _box(ax, x + GAP, f"Linear\n{hs} → 2\n{counts['fc']:,} params", COLOR_FC)

    if residual:
        # u[n] = x[n] + f(window): the last input sample skips the network
        r = 0.4
        cx = x + GAP + r
        _arrow(ax, x, cx - r, "(I, Q)")
        ax.add_patch(Circle((cx, 0), r, fc="white", ec="k", lw=1.2))
        ax.text(cx, 0, "+", ha="center", va="center", fontsize=16)
        top = BOX_H / 2 + 0.6
        ax.plot([x_in_end - BOX_W / 2, x_in_end - BOX_W / 2, cx], [BOX_H / 2 + 0.05, top, top], color="k", lw=1.2)
        ax.annotate("", xy=(cx, r), xytext=(cx, top), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="k"))
        ax.text((x_in_end + cx) / 2, top + 0.08, "x[n] (last sample of the window)", ha="center", va="bottom",
                fontsize=9)
        x = cx + r

    _arrow(ax, x, x + GAP, "(I, Q)" if not residual else None)
    x = _box(ax, x + GAP, out_text, COLOR_IO)

    ax.set_xlim(-0.3, x + 0.3)
    ax.set_ylim(-BOX_H / 2 - 0.4, BOX_H / 2 + (1.2 if residual else 0.6))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{title} — {counts['total']:,} parameters", fontsize=12)
    return fig


def plot_lstm_architecture(model, ws, title="PA LSTM"):
    """PaLSTM: window of ws I/Q samples -> LSTM layers -> Linear -> ŷ[n]. Returns the figure."""
    return _draw(model, ws, f"Input window\nx[n−{ws - 1}] … x[n]\n(I, Q)", "Output\nŷ[n]\n(I, Q)",
                 residual=False, title=title)


def plot_dpd_architecture(dpd, wd, title="DPD LSTM"):
    """DpdLSTM: u[n] = x[n] + f(x[n−wd+1 … n]), with f a PaLSTM. Returns the figure."""
    return _draw(dpd.f, wd, f"Input window\nx[n−{wd - 1}] … x[n]\n(I, Q)", "Pre-distorted\nu[n]\n(I, Q)",
                 residual=True, title=title)
