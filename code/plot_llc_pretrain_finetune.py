"""Plot the LLC over pre-training and over fine-tuning for one M, side by side
with a shared y-axis.

Usage: uv run python plot_llc_pretrain_finetune.py runs/full-model \
           runs/full-model-finetune 24 [out.png]

Reads <sweep>/M<m>/llc/step-*.npz (from modal_llc.py) and the t_crit row of
<sweep>/M<m>/eval.csv for both sweeps. Error bars: standard deviation over
chains. Red dotted line: t_crit(M) of that run. Line color matches M in
plot_eval_sweep.py.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from config import Config
from eval import ckpt_step


def m_color(sweep: Path, m: int) -> np.ndarray:
    """The color of M = m in plot_eval_sweep.py for this sweep."""
    Ms = sorted(Config.load_json(p).Ms[0] for p in sweep.glob("M*/config.json"))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))
    return colors[Ms.index(m)]


def plot_run(ax: Axes, run: Path, color: np.ndarray) -> None:
    files = sorted((run / "llc").glob("step-*.npz"))
    steps = np.array([ckpt_step(p) for p in files])
    fs = [np.load(p) for p in files]
    llc = np.array([float(f["llc"]) for f in fs])
    sd = np.array([np.std(f["llc_chains"], ddof=1) for f in fs])
    ax.errorbar(
        steps, llc, yerr=sd, color=color, lw=1.5, ms=3, fmt="-o", capsize=2
    )
    d = np.genfromtxt(run / "eval.csv", delimiter=",", names=True)
    tc = d["step"][d["is_tcrit"] == 1]
    if len(tc):
        ax.axvline(tc[0], color="red", ls=":", lw=2, label="t_crit(M)")
    ax.set_xscale("log")
    ax.grid(True, which="both", alpha=0.3)


def main() -> None:
    pre, ft, m = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    color = m_color(pre, m)
    _, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    plot_run(ax0, pre / f"M{m}", color)
    plot_run(ax1, ft / f"M{m}", color)
    ax0.set_xlabel("Pre-training step")
    ax1.set_xlabel("Fine-tuning step")
    ax0.set_ylabel("LLC estimate")
    ax0.legend(loc="upper left")
    plt.tight_layout()
    if len(sys.argv) > 4:
        plt.savefig(sys.argv[4], dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
