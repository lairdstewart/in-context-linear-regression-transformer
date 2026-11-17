"""Plot a run's eval.csv (from eval.py): loss on D(M), D(inf) vs step.

Usage: uv run python plot_eval.py runs/<name>/M64
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import Config
from eval import SMOOTH_SIGMA, smooth


def main() -> None:
    run = Path(sys.argv[1])
    cfg = Config.load_json(run / "config.json")
    M = cfg.Ms[0]
    d = np.genfromtxt(run / "eval.csv", delimiter=",", names=True)
    d = d[d["step"] > 0]  # log x-axis
    step = d["step"]

    _, ax = plt.subplots(figsize=(9, 5))
    curves = [("loss_M", f"D(M={M})"), ("loss_inf", "D(∞)")]
    # start=1 keeps colors consistent with earlier plots (D(1) was C0)
    for i, (col, label) in enumerate(curves, start=1):  # faint raw + smoothed
        ax.plot(step, d[col], lw=0.8, color=f"C{i}", alpha=0.3)
        ax.plot(step, smooth(step, d[col]), lw=1.5, color=f"C{i}", label=label)
    ax.plot([], [], color="gray", alpha=0.3, label="raw (faint)")
    ax.plot([], [], color="gray", label=f"smoothed, σ={SMOOTH_SIGMA} decade")
    tc = d["is_tcrit"] == 1  # dot on smoothed D(inf), as in Carroll Fig. 1a
    if tc.any():
        ax.plot(
            step[tc],
            smooth(step, d["loss_inf"])[tc],
            "o",
            ms=8,
            color="C2",
            mec="white",
            zorder=3,
            label=f"t_crit = {step[tc][0]:g}",
        )
    ax.set_xscale("log")  # log x, linear y, as in Carroll Fig. 1a
    ax.set_xlabel("Time t (steps)")
    ax.set_ylabel("Loss")
    ax.set_title(str(run))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left")
    plt.show()


if __name__ == "__main__":
    main()
