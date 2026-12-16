"""Plot fine-tuning projected onto the pre-training PCA (spec: docs/pca.typ).

Usage: uv run python plot_pca_finetune.py runs/<pre> runs/<finetune> [prefix]

Reads <pre>/pca.npz and <finetune>/pca_projected.npz (pca.py). Makes two
figures, saved as <prefix>-pc2.png, <prefix>-residual.png and
<prefix>-ridge-dist.png if a prefix is given, else shown. One panel per M, pre-training and fine-tuning on the same
log step axis (fine-tuning steps restart at 0, so step 0 is left out):

- pc2: PC2 vs. step, smoothed (bold) and raw (faint), with a dot at each
  t_crit. Horizontal lines: PC2 of ridge, of dMMSE_M over the pre-training
  tasks and of dMMSE_M over the new tasks.
- residual: fraction of each checkpoint's centered predictions on D(1) outside
  the kept PCs.
- ridge-dist: RMS difference between each checkpoint's predictions on D(1)
  and ridge's, in the full prediction space (not the PCs).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eval import SMOOTH_SIGMA, smooth
from plot_pca import t_crit_of

PRE_COLOR: str = "#257de0"
FT_COLOR: str = "#f47230"
NEW_COLOR: str = "#00b894"


def panels(Ms: list[int], ylabel: str) -> tuple[plt.Figure, list[plt.Axes]]:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, m in zip(axes.flat, Ms):
        ax.set_title(f"M = {m}")
        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel("step")
    return fig, list(axes.flat)


def curve(
    ax: plt.Axes,
    f: np.lib.npyio.NpzFile,
    m: int,
    y: np.ndarray,
    color: str,
    label: str,
    run: Path,
) -> None:
    rows = (f["M"] == m) & (f["step"] > 0)
    s, y = f["step"][rows], y[rows]
    sm = smooth(s, y)
    ax.plot(s, y, lw=0.6, color=color, alpha=0.25)
    ax.plot(s, sm, lw=1.6, color=color, label=label)
    tc = t_crit_of(run)
    if tc is not None and tc in s:
        j = int(np.flatnonzero(s == tc)[0])
        ax.plot(tc, sm[j], "o", ms=7, color=color, mec="black", zorder=5)


def main() -> None:
    pre_dir, ft_dir = Path(sys.argv[1]), Path(sys.argv[2])
    pre = np.load(pre_dir / "pca.npz")
    ft = np.load(ft_dir / "pca_projected.npz")
    Ms = sorted(set(ft["M"].tolist()))
    base = dict(zip(ft["base_names"].tolist(), ft["base_pc"][:, 1]))
    ev = pre["explained"]

    fig_pc, ax_pc = panels(Ms, f"PC2 ({ev[1]:.1%} of pre-training variance)")
    v = pre["pc"].shape[1]
    fig_res, ax_res = panels(Ms, f"residual outside top {v} PCs")
    fig_d, ax_d = panels(Ms, "RMS distance to ridge on D(1)")
    for m, a, b, c in zip(Ms, ax_pc, ax_res, ax_d):
        for f, run, color, label in (
            (pre, pre_dir, PRE_COLOR, "pre-training"),
            (ft, ft_dir, FT_COLOR, "fine-tuning"),
        ):
            curve(a, f, m, f["pc"][:, 1], color, label, run / f"M{m}")
            curve(b, f, m, f["residual"], color, label, run / f"M{m}")
            ridge = f["base_names"].tolist().index("ridge")
            dist = f["base_dist"][:, ridge]
            curve(c, f, m, dist, color, label, run / f"M{m}")
        a.axhline(base["ridge"], color="black", ls="--", lw=1, label="ridge")
        a.axhline(
            base[f"dmmse_{m}"],
            color=PRE_COLOR,
            ls=":",
            lw=1.2,
            label="dMMSE_M, pre-training tasks",
        )
        a.axhline(
            base[f"dmmse_new_{m}"],
            color=NEW_COLOR,
            ls=":",
            lw=1.2,
            label="dMMSE_M, new tasks",
        )
        b.set_yscale("log")
        c.set_yscale("log")
    note = f"bold: smoothed, σ = {SMOOTH_SIGMA} decade; o = t_crit"
    ax_pc[0].legend(fontsize=8, title=note, title_fontsize=7)
    ax_res[0].legend(fontsize=8, title=note, title_fontsize=7)
    ax_d[0].legend(fontsize=8, title=note, title_fontsize=7)
    for fig in (fig_pc, fig_res, fig_d):
        fig.tight_layout()
    if len(sys.argv) > 3:
        fig_pc.savefig(f"{sys.argv[3]}-pc2.png", dpi=150, bbox_inches="tight")
        fig_res.savefig(
            f"{sys.argv[3]}-residual.png", dpi=150, bbox_inches="tight"
        )
        fig_d.savefig(
            f"{sys.argv[3]}-ridge-dist.png", dpi=150, bbox_inches="tight"
        )
    else:
        plt.show()


if __name__ == "__main__":
    main()
