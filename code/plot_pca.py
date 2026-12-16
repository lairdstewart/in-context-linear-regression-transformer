"""Plot a sweep's pca.npz (from pca.py): PC1 vs PC2 per M, and each PC vs step.

Usage: uv run python plot_pca.py runs/<name> [out.png]

Raw curves are faint; bold curves are smoothed with the same Gaussian in
log10(step) as the loss curves (eval.smooth), applied per run and per PC after
the PCA, as in Carroll App. D. Dots mark t_crit(M) on the smoothed curves where
the run has an eval.csv (from eval.py). In the PC1-PC2 plane, ridge (square)
and each dMMSE_M (diamond) are projected as in Carroll Fig. 1. Saved to out.png
if given, else shown.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eval import SMOOTH_SIGMA, smooth


def t_crit_of(run: Path) -> int | None:
    csv = run / "eval.csv"
    if not csv.exists():
        return None
    d = np.genfromtxt(csv, delimiter=",", names=True)
    tc = d["step"][d["is_tcrit"] == 1]
    return int(tc[0]) if len(tc) else None


def main() -> None:
    sweep = Path(sys.argv[1])
    f = np.load(sweep / "pca.npz")
    M, step, pc, explained = f["M"], f["step"], f["pc"], f["explained"]
    v = pc.shape[1]
    Ms = sorted(set(M.tolist()))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))

    fig = plt.figure(figsize=(13, 2.2 * max(v, 3)))
    grid = fig.add_gridspec(v, 2, width_ratios=(1.2, 1))
    plane = fig.add_subplot(grid[:, 0])
    over_time = [fig.add_subplot(grid[i, 1]) for i in range(v)]

    for m, c in zip(Ms, colors):
        rows = M == m
        s, p = step[rows], pc[rows]
        late = s > 0  # log x-axis; smoothing is in log10(step)
        sm = np.stack([smooth(s[late], p[late, i]) for i in range(v)], axis=1)
        plane.plot(p[:, 0], p[:, 1], lw=0.6, color=c, alpha=0.25)
        plane.plot(sm[:, 0], sm[:, 1], lw=1.5, color=c, label=f"M={m}")
        plane.plot(p[0, 0], p[0, 1], "x", color=c)  # first checkpoint
        for i, ax in enumerate(over_time):
            ax.plot(s[late], p[late, i], lw=0.6, color=c, alpha=0.25)
            ax.plot(s[late], sm[:, i], lw=1.5, color=c)
        tc = t_crit_of(sweep / f"M{m}")
        if tc is not None and tc in s[late]:
            j = int(np.flatnonzero(s[late] == tc)[0])
            plane.plot(*sm[j, :2], "o", ms=9, color=c, mec="black", zorder=5)
            for i, ax in enumerate(over_time):
                ax.plot(tc, sm[j, i], "o", ms=7, color=c, mec="black", zorder=5)

    if "base_names" in f:
        base = dict(zip(f["base_names"].tolist(), f["base_pc"]))
        plane.plot(*base["ridge"][:2], "s", ms=9, color="black", label="ridge")
        for m, c in zip(Ms, colors):
            plane.plot(*base[f"dmmse_{m}"][:2], "D", ms=8, color=c, mec="black")
        plane.plot([], [], "D", color="gray", mec="black", label="dMMSE_M")
    plane.set_xlabel(f"PC1 ({explained[0]:.1%})")
    plane.set_ylabel(f"PC2 ({explained[1]:.1%})")
    plane.set_title(f"{sweep} (fit: {f['fit']}; x = first ckpt, o = t_crit)")
    plane.plot([], [], color="gray", alpha=0.25, label="raw (faint)")
    plane.plot([], [], color="gray", label=f"smoothed, σ={SMOOTH_SIGMA} decade")
    plane.legend()
    plane.grid(True, alpha=0.3)
    for i, ax in enumerate(over_time):
        ax.set_xscale("log")
        ax.set_ylabel(f"PC{i + 1}")
        ax.grid(True, which="both", alpha=0.3)
    over_time[-1].set_xlabel("Time t (steps)")
    fig.tight_layout()
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
