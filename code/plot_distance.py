"""Plot distance to ridge and dMMSE over training (spec: docs/pca.typ).

Usage: uv run python plot_distance.py runs/<pre> runs/<finetune> [prefix]

Reads distance.npz from both sweeps (distance.py). Saves <prefix>.png and
<prefix>-tcrit.png if a prefix is given, else shows them. Log step axis
(fine-tuning steps restart at 0, so step 0 is left out), linear distance.

- <prefix>.png: left, pre-training on D(1); right, fine-tuning on D_new(1).
  Per M, distance to ridge (solid) and to memorization, dMMSE_M (dashed;
  pre-training or new tasks), smoothed (bold) over raw (faint), dot at each run's t_crit.
- <prefix>-tcrit.png: per M, distance on D_new(1) from each fine-tuning
  checkpoint to that M's pre-training checkpoint at t_crit.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eval import SMOOTH_SIGMA, smooth
from plot_pca import t_crit_of


def curve(
    ax: plt.Axes,
    f: np.lib.npyio.NpzFile,
    m: int,
    key: str,
    color: tuple,
    ls: str,
    run: Path,
    label: str | None,
) -> None:
    rows = (f["M"] == m) & (f["step"] > 0)
    s, y = f["step"][rows], f[key][rows]
    sm = smooth(s, y)
    ax.plot(s, y, lw=0.5, ls=ls, color=color, alpha=0.2)
    ax.plot(s, sm, lw=1.6, ls=ls, color=color, label=label)
    tc = t_crit_of(run)
    if tc is not None and tc in s:
        j = int(np.flatnonzero(s == tc)[0])
        ax.plot(tc, sm[j], "o", ms=6, color=color, mec="black", zorder=5)


def style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_xlabel("step")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="both", alpha=0.3)


def main() -> None:
    pre_dir, ft_dir = Path(sys.argv[1]), Path(sys.argv[2])
    pre = np.load(pre_dir / "distance.npz")
    ft = np.load(ft_dir / "distance.npz")
    Ms = sorted(set(ft["M"].tolist()))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))
    note = f"bold: smoothed, σ = {SMOOTH_SIGMA} decade; o = t_crit"

    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for m, c in zip(Ms, colors):
        for ax, f, d in ((a, pre, pre_dir), (b, ft, ft_dir)):
            run = d / f"M{m}"
            curve(ax, f, m, "ridge", c, "-", run, f"M = {m}")
            curve(ax, f, m, "dmmse", c, "--", run, None)
    style(a, "Pre-training, on D(1)")
    style(b, "Fine-tuning, on D_new(1)")
    a.set_ylabel("L2 distance of predictions")
    a.plot([], [], "k-", label="to ridge")
    a.plot([], [], "k--", label="to memorization")
    a.legend(fontsize=8, title=note, title_fontsize=7, ncol=2)
    fig.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(8, 5.5))
    for m, c in zip(Ms, colors):
        curve(ax2, ft, m, "tcrit", c, "-", ft_dir / f"M{m}", f"M = {m}")
    style(ax2, "Fine-tuning: distance to the pre-training t_crit checkpoint")
    ax2.set_ylabel("L2 distance of predictions on D_new(1)")
    ax2.legend(fontsize=8, title=note, title_fontsize=7)
    fig2.tight_layout()

    if len(sys.argv) > 3:
        fig.savefig(f"{sys.argv[3]}.png", dpi=150, bbox_inches="tight")
        fig2.savefig(f"{sys.argv[3]}-tcrit.png", dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
