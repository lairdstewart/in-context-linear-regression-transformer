"""Plot the SGLD calibration sweep of modal_llc.py (as Carroll Fig. F.1).

Usage: uv run python plot_llc_calibration.py runs/llc-calibration [out.png]
       [--traces EPS NBETA out.png]

One panel per pilot checkpoint: the LLC estimate against step size epsilon,
one line per n * beta (points: the two chains; line: their mean). Missing
points are chains that diverged. With --traces, plots the loss traces of every
pilot at one (epsilon, nbeta).
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(d: Path) -> dict[tuple[int, int], list[dict[str, np.ndarray]]]:
    """{(M, step): [npz per nbeta, sorted by nbeta]}."""
    out: dict[tuple[int, int], list[dict[str, np.ndarray]]] = defaultdict(list)
    for p in d.glob("*.npz"):
        f = dict(np.load(p))
        out[int(f["M"]), int(f["step"])].append(f)
    for v in out.values():
        v.sort(key=lambda f: float(f["nbeta"]))
    return dict(sorted(out.items()))


def chain_llcs(f: dict[str, np.ndarray]) -> np.ndarray:
    """(eps, chains) LLC estimates; NaN where a chain diverged."""
    draws = f["traces"][..., int(f["burnin"]) :]
    llc = float(f["nbeta"]) * (draws.mean(axis=-1) - float(f["init_loss"]))
    return np.where(np.isfinite(llc) & (np.abs(llc) < 1e6), llc, np.nan)


def plot_sweep(d: Path, out: Path) -> None:
    pilots = load(d)
    n = len(pilots)
    cols = 3
    rows = -(-n // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False
    )
    cmap = plt.get_cmap("plasma")
    for ax, ((M, step), fs) in zip(axes.flat, pilots.items()):
        for i, f in enumerate(fs):
            eps = f["epsilons"]
            llc = chain_llcs(f)
            ok = np.isfinite(llc).any(axis=1)
            c = cmap(i / max(len(fs) - 1, 1) * 0.85)
            ax.plot(
                eps[ok],
                np.nanmean(llc[ok], axis=1),
                "-",
                color=c,
                label=f"nβ={float(f['nbeta']):g}",
            )
            for ch in llc.T:
                ax.plot(eps, ch, ".", color=c, ms=4)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(f"M={M}, step {step}")
        ax.set_xlabel("ε")
        ax.set_ylabel("LLC estimate")
        ax.grid(True, alpha=0.3)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(out)


def plot_traces(d: Path, eps: float, nbeta: float, out: Path) -> None:
    pilots = load(d)
    n = len(pilots)
    cols = 3
    rows = -(-n // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False
    )
    for ax, ((M, step), fs) in zip(axes.flat, pilots.items()):
        f = next(f for f in fs if float(f["nbeta"]) == nbeta)
        i = int(np.argmin(np.abs(np.log(f["epsilons"] / eps))))
        for tr in f["traces"][i]:
            ax.plot(tr, lw=0.5, alpha=0.8)
        ax.axhline(float(f["init_loss"]), color="k", ls="--", lw=1)
        ax.axvline(int(f["burnin"]), color="k", ls=":", lw=1)
        llc = np.nanmean(chain_llcs(f)[i])
        ax.set_title(f"M={M}, step {step}: LLC {llc:.1f}")
        ax.set_xlabel("SGLD step")
        ax.set_ylabel("batch MSE")
        ax.grid(True, alpha=0.3)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(f"ε={eps:g}, nβ={nbeta:g}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("out", type=Path, nargs="?", default=None)
    p.add_argument("--traces", nargs=3, metavar=("EPS", "NBETA", "OUT"))
    args = p.parse_args()
    if args.traces:
        eps, nbeta, out = args.traces
        plot_traces(args.dir, float(eps), float(nbeta), Path(out))
    else:
        plot_sweep(args.dir, args.out or args.dir / "calibration.png")


if __name__ == "__main__":
    main()
