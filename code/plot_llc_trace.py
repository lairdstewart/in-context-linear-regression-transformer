"""Plot the SGLD loss traces of one LLC estimate (as Carroll Fig. F.2).

Usage: uv run python plot_llc_trace.py runs/<name>/M64/llc/step-150000.npz

One line per chain: the SGLD batch loss at every step. Dashed: l_n(w*).
Dotted vertical line: end of burn-in.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    path = sys.argv[1]
    f = np.load(path)
    traces: np.ndarray = f["traces"]
    lcfg = json.loads(str(f["config"]))

    _, ax = plt.subplots(figsize=(9, 5))
    for c, tr in enumerate(traces):
        ax.plot(tr, lw=0.5, alpha=0.7, label=f"chain {c}")
    ax.axhline(float(f["init_loss"]), color="k", ls="--", lw=1, label="l_n(w*)")
    ax.axvline(lcfg["burnin"], color="k", ls=":", lw=1, label="end of burn-in")
    ax.set_xlabel("SGLD step")
    ax.set_ylabel("batch MSE loss")
    ax.set_title(
        f"{path}  (llc {float(f['llc']):.2f}, "
        f"nβ={lcfg['nbeta']:g}, ε={lcfg['epsilon']:g}, γ={lcfg['gamma']:g})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize="small", ncols=2)
    plt.show()


if __name__ == "__main__":
    main()
