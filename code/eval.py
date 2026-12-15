"""Evaluate saved checkpoints on D(1), D(M), D(inf) (spec: docs/evaluation.typ).

Usage: uv run python eval.py runs/<name>/M64   (one run)
       uv run python eval.py runs/<name>       (every M*/ in a sweep)

Writes <run>/eval.csv: step,loss_1,loss_M,loss_inf,is_tcrit, with a loss_M_new
column (D(M) on the new tasks) before is_tcrit for fine-tuning runs. Rerun-safe:
only
checkpoints missing from eval.csv are evaluated, so it can be run mid-training
to catch up. The file is rewritten every time because t_crit (the step
minimizing smoothed loss_inf) can move as checkpoints arrive.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import data
from config import Config
from model import make_model

SMOOTH_SIGMA: float = 0.1  # Gaussian width in decades of log10(step)
COLS: tuple[str, ...] = ("loss_1", "loss_M", "loss_inf")
FINETUNE_COLS: tuple[str, ...] = COLS + ("loss_M_new",)

Row = tuple[float, ...]  # one loss per column, loss_inf third


def columns(cfg: Config) -> tuple[str, ...]:
    return FINETUNE_COLS if cfg.finetune_from else COLS


def smooth(steps: np.ndarray, y: np.ndarray, sigma=SMOOTH_SIGMA) -> np.ndarray:
    """Gaussian-weighted average of y in log10(step) space. Needs steps > 0."""
    x = np.log10(steps)
    w = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sigma) ** 2)
    return (w @ y) / w.sum(axis=1)


def t_crit(steps: np.ndarray, loss_inf: np.ndarray) -> int | None:
    """Step minimizing smoothed loss_inf, ignoring step 0 (log undefined)."""
    keep = steps > 0
    if not keep.any():
        return None
    s = steps[keep]
    return int(s[np.argmin(smooth(s, loss_inf[keep]))])


def ckpt_step(path: Path) -> int:
    return int(path.stem.removeprefix("step-"))


def read_eval_csv(path: Path) -> dict[int, Row]:
    if not path.exists():
        return {}
    rows: dict[int, Row] = {}
    for line in path.read_text().splitlines()[1:]:
        step, *losses, _ = line.split(",")
        rows[int(step)] = tuple(float(l) for l in losses)
    return rows


def write_eval_csv(
    path: Path, rows: dict[int, Row], cols: tuple[str, ...] = COLS
) -> int | None:
    """Write rows sorted by step with the is_tcrit column. Returns t_crit."""
    steps = np.array(sorted(rows))
    tc = t_crit(steps, np.array([rows[s][2] for s in steps]))
    lines = ["step," + ",".join(cols) + ",is_tcrit"]
    for s in steps:
        losses = ",".join(f"{l:.8g}" for l in rows[s])
        lines.append(f"{s},{losses},{int(s == tc)}")
    path.write_text("\n".join(lines) + "\n")
    return tc


def eval_run(run: Path) -> None:
    cfg = Config.load_json(run / "config.json")
    M = cfg.Ms[0]
    cols = columns(cfg)
    csv = run / "eval.csv"
    rows = read_eval_csv(csv)
    todo = [
        p
        for p in sorted((run / "checkpoints").glob("step-*.pt"), key=ckpt_step)
        if ckpt_step(p) not in rows
    ]
    if todo:
        sets = data.make_eval_sets(cfg, M)
        order = [sets[c.removeprefix("loss_")] for c in cols]
        model = make_model(cfg).eval()  # CPU: reproducible, fast enough
        for p in tqdm(todo, desc=f"M={M}", dynamic_ncols=True):
            model.load_state_dict(torch.load(p, map_location="cpu"))
            with torch.no_grad():  # same loss as training
                rows[ckpt_step(p)] = tuple(
                    F.mse_loss(model(xs, ys), ys).item() for xs, ys in order
                )
    tc = write_eval_csv(csv, rows, cols)
    print(f"M={M}: {len(todo)} new, {len(rows)} total, t_crit={tc} ({csv})")


def run_dirs(path: Path) -> list[Path]:
    """`path` itself if it is a run, else its M*/ runs sorted by M."""
    if (path / "config.json").exists():
        return [path]
    runs = [p for p in path.glob("M*") if (p / "config.json").exists()]
    if not runs:
        raise SystemExit(f"no runs in {path}")
    return sorted(runs, key=lambda p: int(p.name[1:]))


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate checkpoints.")
    p.add_argument(
        "dir", type=Path, help="a run (runs/x/M64) or sweep (runs/x)"
    )
    args = p.parse_args()
    for run in run_dirs(args.dir):
        eval_run(run)


if __name__ == "__main__":
    main()
