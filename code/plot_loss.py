"""Plot a training loss.csv (step,lr,loss).

Usage: uv run python plot_loss.py runs/<name>/M64/loss.csv
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

ALPHA = 0.01  # EMA weight; smaller is smoother


def ema(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def main() -> None:
    path = sys.argv[1]
    step, _, loss = np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)

    _, ax = plt.subplots(figsize=(9, 5))
    ax.plot(step, loss, lw=0.5, alpha=0.3, label="loss")
    ax.plot(step, ema(loss, ALPHA), lw=1.5, label=f"EMA (α={ALPHA})")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE loss")
    ax.set_title(f"{path}  (step {int(step[-1])}, loss {loss[-1]:.4g})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right")
    plt.show()


if __name__ == "__main__":
    main()
