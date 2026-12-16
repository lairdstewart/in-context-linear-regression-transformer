"""Plot the LLC over pre-training (or fine-tuning) for every M of a sweep (Carroll Fig. G.2).

Usage: uv run python plot_llc_over_time.py runs/<name> [out.png] [title]

Reads runs/<name>/M<m>/llc/step-*.npz (from llc.py or modal_llc.py); Ms
without any are skipped. Error bars: standard deviation over chains. Circles:
the LLC at the checkpoint nearest t_crit(M), from eval.csv. Colors match
plot_eval_sweep.py.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import Config
from eval import ckpt_step


def main() -> None:
    sweep = Path(sys.argv[1])
    runs = sorted(sweep.glob("M*/config.json"))
    Ms = sorted(Config.load_json(p).Ms[0] for p in runs)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))

    _, ax = plt.subplots(figsize=(9, 5))
    for m, c in zip(Ms, colors):
        files = sorted((sweep / f"M{m}" / "llc").glob("step-*.npz"))
        if not files:
            continue
        steps = np.array([ckpt_step(p) for p in files])
        fs = [np.load(p) for p in files]
        llc = np.array([float(f["llc"]) for f in fs])
        sd = np.array([np.std(f["llc_chains"], ddof=1) for f in fs])
        ax.errorbar(
            steps,
            llc,
            yerr=sd,
            color=c,
            lw=1.5,
            ms=3,
            fmt="-o",
            capsize=2,
            label=f"M={m}",
        )
        csv = sweep / f"M{m}" / "eval.csv"
        if csv.exists():
            d = np.genfromtxt(csv, delimiter=",", names=True)
            tc = d["step"][d["is_tcrit"] == 1]
            if len(tc):
                i = int(np.argmin(np.abs(np.log(steps / tc[0]))))
                ax.axvline(tc[0], color=c, ls=":", lw=1)
                ax.plot(
                    steps[i], llc[i], "o", ms=8, color=c, mec="black", zorder=3
                )
    ax.plot([], [], ":", color="gray", label="t_crit(M)")
    ax.set_xscale("log")
    ax.set_xlabel("Time t (steps)")
    ax.set_ylabel("LLC estimate")
    ax.set_title(sys.argv[3] if len(sys.argv) > 3 else str(sweep))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left")
    if len(sys.argv) > 2:
        plt.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
