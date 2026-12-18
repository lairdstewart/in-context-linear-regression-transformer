"""Plot distance to ridge and dMMSE over training (spec: docs/pca.typ).

Usage: uv run python plot_distance.py runs/<pre> runs/<finetune> [prefix]
       [--all-tasks|--inf] [--m M] [--plain]

Reads distance.npz from both sweeps (distance.py). Saves <prefix>.png and
<prefix>-tcrit.png if a prefix is given, else shows them. Log step axis
(fine-tuning steps restart at 0, so step 0 is left out), linear distance.

- <prefix>.png: left, pre-training on D(1); right, fine-tuning on D_new(1).
  Per M, distance to ridge (solid) and to memorization, dMMSE_M (dashed;
  pre-training or new tasks), smoothed (bold) over raw (faint), dot at each run's t_crit.
- With --all-tasks: the same two panels from distance_M.npz (each run's own
  M tasks: D(M), D_new(M)), saved as <prefix>.png alone. With --inf, the
  same from distance_inf.npz (both panels on D(inf)).
- With --m M (and --all-tasks or --inf): one run only, ridge and
  memorization as two colors in each panel, no titles, t_crit as a red
  dotted vertical line.
- With --plain: no panel titles and no t_crit dots.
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
    run: Path | None,
    label: str | None,
) -> None:
    rows = (f["M"] == m) & (f["step"] > 0)
    s, y = f["step"][rows], f[key][rows]
    sm = smooth(s, y)
    ax.plot(s, y, lw=0.5, ls=ls, color=color, alpha=0.2)
    ax.plot(s, sm, lw=1.6, ls=ls, color=color, label=label)
    tc = t_crit_of(run) if run is not None else None
    if tc is not None and tc in s:
        j = int(np.flatnonzero(s == tc)[0])
        ax.plot(tc, sm[j], "o", ms=6, color=color, mec="black", zorder=5)


def style(ax: plt.Axes, title: str) -> None:
    if title:
        ax.set_title(title)
    ax.set_xscale("log")
    ax.set_xlabel("step")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="both", alpha=0.3)


def one_m(
    pre: np.lib.npyio.NpzFile,
    ft: np.lib.npyio.NpzFile,
    pre_dir: Path,
    ft_dir: Path,
    m: int,
) -> plt.Figure:
    """Both panels for one M: ridge and memorization in two colors, t_crit
    as a red dotted vertical line, no titles."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, f, d in zip(axes, (pre, ft), (pre_dir, ft_dir)):
        rows = (f["M"] == m) & (f["step"] > 0)
        s = f["step"][rows]
        for key, color, label in (
            ("ridge", "#257de0", "to ridge"),
            ("dmmse", "#f47230", "to memorization"),
        ):
            y = f[key][rows]
            ax.plot(s, y, lw=0.5, color=color, alpha=0.25)
            ax.plot(s, smooth(s, y), lw=1.8, color=color, label=label)
        tc = t_crit_of(d / f"M{m}")
        if tc is not None:
            ax.axvline(tc, color="red", ls=":", lw=1.5, label="t_crit")
        style(ax, "")
    axes[0].set_ylabel("L2 distance of predictions")
    axes[0].legend(
        fontsize=8,
        title=f"M = {m}; bold: smoothed, σ = {SMOOTH_SIGMA} decade",
        title_fontsize=7,
    )
    fig.tight_layout()
    return fig


def main() -> None:
    probe = (
        "inf"
        if "--inf" in sys.argv
        else "M" if "--all-tasks" in sys.argv else "1"
    )
    all_tasks = probe != "1"
    plain = "--plain" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--plain"]
    one = None
    if "--m" in sys.argv:
        i = sys.argv.index("--m")
        one = int(sys.argv[i + 1])
        sys.argv = sys.argv[:i] + sys.argv[i + 2 :]
    args = [a for a in sys.argv if a not in ("--all-tasks", "--inf")]
    pre_dir, ft_dir = Path(args[1]), Path(args[2])
    name = f"distance_{probe}.npz" if all_tasks else "distance.npz"
    pre = np.load(pre_dir / name)
    ft = np.load(ft_dir / name)
    if one is not None:
        fig = one_m(pre, ft, pre_dir, ft_dir, one)
        if len(args) > 3:
            fig.savefig(f"{args[3]}.png", dpi=150, bbox_inches="tight")
        else:
            plt.show()
        return
    Ms = sorted(set(ft["M"].tolist()))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ms)))
    note = f"bold: smoothed, σ = {SMOOTH_SIGMA} decade"
    if not plain:
        note += "; o = t_crit"

    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for m, c in zip(Ms, colors):
        for ax, f, d in ((a, pre, pre_dir), (b, ft, ft_dir)):
            run = None if plain else d / f"M{m}"
            curve(ax, f, m, "ridge", c, "-", run, f"M = {m}")
            curve(ax, f, m, "dmmse", c, "--", run, None)
    if plain:
        style(a, "")
        style(b, "")
    elif probe == "inf":
        style(a, "Pre-training, on D(∞)")
        style(b, "Fine-tuning, on D(∞)")
    else:
        style(a, f"Pre-training, on D({probe})")
        style(b, f"Fine-tuning, on D_new({probe})")
    a.set_ylabel("L2 distance of predictions")
    a.plot([], [], "k-", label="to ridge")
    a.plot([], [], "k--", label="to memorization")
    a.legend(fontsize=8, title=note, title_fontsize=7, ncol=2)
    fig.tight_layout()
    if all_tasks:
        if len(args) > 3:
            fig.savefig(f"{args[3]}.png", dpi=150, bbox_inches="tight")
        else:
            plt.show()
        return

    fig2, ax2 = plt.subplots(figsize=(8, 5.5))
    for m, c in zip(Ms, colors):
        curve(ax2, ft, m, "tcrit", c, "-", ft_dir / f"M{m}", f"M = {m}")
    style(ax2, "Fine-tuning: distance to the pre-training t_crit checkpoint")
    ax2.set_ylabel("L2 distance of predictions on D_new(1)")
    ax2.legend(fontsize=8, title=note, title_fontsize=7)
    fig2.tight_layout()

    if len(args) > 3:
        fig.savefig(f"{args[3]}.png", dpi=150, bbox_inches="tight")
        fig2.savefig(f"{args[3]}-tcrit.png", dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
