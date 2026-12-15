"""Plot D(inf) loss vs step for every M in a sweep (Carroll Fig. 1a).

Usage: uv run python plot_eval_sweep.py runs/<name> [out.png]

Reads each runs/<name>/M<m>/eval.csv (from eval.py); Ms without one are
skipped. Colors match plot_pca.py.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import Config
from eval import SMOOTH_SIGMA, smooth


def main() -> None:
    sweep = Path(sys.argv[1])
    runs = sorted(sweep.glob("M*/config.json"))
    Ms = sorted(Config.load_json(p).Ms[0] for p in runs)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))

    _, ax = plt.subplots(figsize=(9, 5))
    for m, c in zip(Ms, colors):
        csv = sweep / f"M{m}" / "eval.csv"
        if not csv.exists():
            print(f"skipping M={m}: no eval.csv")
            continue
        d = np.genfromtxt(csv, delimiter=",", names=True)
        d = d[d["step"] > 0]  # log x-axis
        step, y = d["step"], d["loss_inf"]
        ys = smooth(step, y)
        ax.plot(step, y, lw=0.8, color=c, alpha=0.3)
        ax.plot(step, ys, lw=1.5, color=c, label=f"M={m}")
        tc = d["is_tcrit"] == 1
        if tc.any():
            ax.plot(step[tc], ys[tc], "o", ms=8, color=c, mec="black", zorder=3)
    ax.plot([], [], color="gray", alpha=0.3, label="raw (faint)")
    ax.plot([], [], color="gray", label=f"smoothed, σ={SMOOTH_SIGMA} decade")
    ax.plot([], [], "o", color="gray", mec="black", label="t_crit(M)")
    ax.set_xscale("log")  # log x, linear y, as in Carroll Fig. 1a
    ax.set_xlabel("Time t (steps)")
    ax.set_ylabel("D(∞) loss")
    ax.set_title(str(sweep))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left")
    if len(sys.argv) > 2:
        plt.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
