"""Plot fine-tuning against pre-training (docs/experiment.typ, Fine-tuning).

Usage: uv run python plot_finetune.py runs/<pre> runs/<finetune> [prefix]

Reads M*/eval.csv of both sweeps (from eval.py). Makes three figures, saved as
<prefix>-dinf.png, <prefix>-losses.png and <prefix>-continued.png if a prefix
is given, else shown:

- dinf: smoothed D(inf) loss vs. step for every M, pre-training (left) and
  fine-tuning (right) on the same axes, with a dot at each t_crit. Colors match
  plot_eval_sweep.py.
- losses: one panel per M, fine-tuning only: smoothed D(inf), D(M) on the
  original tasks and D(M) on the new tasks.
- continued: the dinf figure on one log x-axis, fine-tuning step t plotted at
  T + t, where T is the last pre-training step. Each phase is smoothed
  separately.

Dashed lines: the loss of predicting 0 on each eval set, the mean of y^2 over
the set (one gray line for D(inf), which is the same set for every M).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import data
from config import Config
from eval import SMOOTH_SIGMA, smooth

# Fixed series colors (validated categorical slots 1-3).
SERIES: dict[str, tuple[str, str]] = {
    "loss_inf": ("D(∞)", "#257de0"),
    "loss_M": ("D(M), original tasks", "#f47230"),
    "loss_M_new": ("D(M), new tasks", "#00b894"),
}


def load(run: Path) -> np.ndarray:
    d = np.genfromtxt(run / "eval.csv", delimiter=",", names=True)
    return d[d["step"] > 0]  # log x-axis


def sweep_Ms(sweep: Path) -> list[int]:
    return sorted(
        Config.load_json(p).Ms[0] for p in sweep.glob("M*/config.json")
    )


def zero_loss(cfg: Config, M: int) -> dict[str, float]:
    """Loss of predicting 0 on each eval set: mean y^2, keyed by eval.csv
    column."""
    sets = data.make_eval_sets(cfg, M)
    return {f"loss_{k}": float((ys**2).mean()) for k, (_, ys) in sets.items()}


def plot_dinf(pre: Path, ft: Path, Ms: list[int]) -> plt.Figure:
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, sweep, title in (
        (axes[0], pre, "Pre-training"),
        (axes[1], ft, "Fine-tuning on M new tasks"),
    ):
        for m, c in zip(Ms, colors):
            d = load(sweep / f"M{m}")
            step, ys = d["step"], smooth(d["step"], d["loss_inf"])
            ax.plot(step, d["loss_inf"], lw=0.8, color=c, alpha=0.25)
            ax.plot(step, ys, lw=1.5, color=c, label=f"M={m}")
            tc = d["is_tcrit"] == 1
            ax.plot(step[tc], ys[tc], "o", ms=8, color=c, mec="black", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("Time t (steps since the start of this phase)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    zero = zero_loss(Config.load_json(ft / f"M{Ms[0]}" / "config.json"), Ms[0])
    for ax in axes:
        ax.axhline(zero["loss_inf"], color="gray", lw=1, ls="--")
    axes[0].set_ylabel("D(∞) loss")
    axes[1].plot([], [], "o", color="gray", mec="black", label="t_crit(M)")
    axes[1].plot([], [], color="gray", lw=1, ls="--", label="predict 0")
    axes[1].legend(loc="lower left")
    fig.suptitle(
        f"D(∞) loss, raw (faint) and smoothed (σ={SMOOTH_SIGMA} decade)"
    )
    fig.tight_layout()
    return fig


def plot_losses(ft: Path, Ms: list[int]) -> plt.Figure:
    cols = 3
    rows = -(-len(Ms) // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(13, 3.6 * rows), sharex=True, sharey=True
    )
    for ax, m in zip(axes.flat, Ms):
        d = load(ft / f"M{m}")
        zero = zero_loss(Config.load_json(ft / f"M{m}" / "config.json"), m)
        # Staggered dashes, so lines at (nearly) the same level stay visible.
        for i, (col, (_, c)) in enumerate(SERIES.items()):
            ax.axhline(zero[col], color=c, lw=1.2, ls=(4 * i, (4, 8)))
        for col, (label, c) in SERIES.items():
            ax.plot(
                d["step"], smooth(d["step"], d[col]), lw=2, color=c, label=label
            )
        ax.set_xscale("log")
        ax.set_title(f"M={m}")
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Fine-tuning step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Loss (smoothed)")
    axes.flat[0].plot([], [], color="gray", lw=1, ls="--", label="predict 0")
    axes.flat[0].legend(loc="lower left")
    fig.tight_layout()
    return fig


def plot_continued(pre: Path, ft: Path, Ms: list[int]) -> plt.Figure:
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    T = 0.0
    for m, c in zip(Ms, colors):
        d_pre, d_ft = load(pre / f"M{m}"), load(ft / f"M{m}")
        T = d_pre["step"][-1]
        for i, (step, d) in enumerate(
            ((d_pre["step"], d_pre), (T + d_ft["step"], d_ft))
        ):
            ys = smooth(d["step"], d["loss_inf"])
            ax.plot(step, d["loss_inf"], lw=0.8, color=c, alpha=0.25)
            ax.plot(
                step, ys, lw=1.5, color=c, label=f"M={m}" if i == 0 else None
            )
            tc = d["is_tcrit"] == 1
            ax.plot(step[tc], ys[tc], "o", ms=8, color=c, mec="black", zorder=3)
    zero = zero_loss(Config.load_json(ft / f"M{Ms[0]}" / "config.json"), Ms[0])
    ax.axhline(zero["loss_inf"], color="gray", lw=1, ls="--", label="predict 0")
    ax.axvline(
        T,
        color="black",
        lw=1,
        ls=":",
        label=f"fine-tuning starts ({T / 1000:.0f}k)",
    )
    ax.plot([], [], "o", color="gray", mec="black", label="t_crit(M)")
    ax.set_xscale("log")
    ax.set_xlabel("Total steps (pre-training, then fine-tuning)")
    ax.set_ylabel("D(∞) loss")
    ax.set_title(
        "D(∞) loss, pre-training continued by fine-tuning on M new tasks"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def main() -> None:
    pre, ft = Path(sys.argv[1]), Path(sys.argv[2])
    Ms = sweep_Ms(ft)
    figs = {
        "dinf": plot_dinf(pre, ft, Ms),
        "losses": plot_losses(ft, Ms),
        "continued": plot_continued(pre, ft, Ms),
    }
    if len(sys.argv) > 3:
        for name, fig in figs.items():
            fig.savefig(
                f"{sys.argv[3]}-{name}.png", dpi=150, bbox_inches="tight"
            )
    else:
        plt.show()


if __name__ == "__main__":
    main()
