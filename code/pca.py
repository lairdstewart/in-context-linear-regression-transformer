"""Joint trajectory PCA over a sweep (spec: docs/pca.typ).

Usage: uv run python pca.py runs/<name> [--fit all|log] [--v 4]

1. Per run: predictions of every checkpoint on D(1), saved to
   <run>/preds_1.npz (steps, preds of shape (checkpoints, B*K)). Rerun-safe
   like eval.py: only checkpoints not in the file are computed.
2. Per sweep: stack all runs' rows, fit PCA on the rows chosen by --fit
   (all checkpoints, or only the log-spaced ones), project every row, and save
   runs/<name>/pca.npz. Plot with plot_pca.py.
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import data
from config import Config
from eval import ckpt_step, run_dirs
from model import make_model
from train import log_checkpoint_steps


def d1_inputs(cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """D(1) as (xs, ys): the same sequences eval.py uses for loss_1."""
    tasks = data.make_task_array(cfg)
    xs, ys, _ = data.make_eval_set(cfg, tasks[:1], 1)
    return xs, ys


def read_preds(path: Path) -> dict[int, np.ndarray]:
    if not path.exists():
        return {}
    f = np.load(path)
    return {int(s): p for s, p in zip(f["steps"], f["preds"])}


def predict_run(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """Predictions on D(1) for every checkpoint of `run`, cached in
    preds_1.npz. Returns steps (n,) and preds (n, B*K), sorted by step.

    Row layout: sequence-major, i.e. preds[i, b*K + k] = yhat_{k+1} of
    sequence b.
    """
    cfg = Config.load_json(run / "config.json")
    path = run / "preds_1.npz"
    rows = read_preds(path)
    todo = [
        p
        for p in sorted((run / "checkpoints").glob("step-*.pt"), key=ckpt_step)
        if ckpt_step(p) not in rows
    ]
    if todo:
        xs, ys = d1_inputs(cfg)
        model = make_model(cfg).eval()  # CPU, as in eval.py
        for p in tqdm(todo, desc=f"M={cfg.Ms[0]}", dynamic_ncols=True):
            model.load_state_dict(torch.load(p, map_location="cpu"))
            with torch.no_grad():
                rows[ckpt_step(p)] = model(xs, ys).reshape(-1).numpy()
    steps = np.array(sorted(rows))
    preds = np.stack([rows[s] for s in steps]).astype(np.float32)
    if todo:
        np.savez(path, steps=steps, preds=preds)
    return steps, preds


@dataclasses.dataclass
class PCA:
    mean: np.ndarray  # (B*K,)
    components: np.ndarray  # (v, B*K), unit rows
    explained: np.ndarray  # (v,) fraction of the fit rows' variance

    def project(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) @ self.components.T


def fit_pca(X: np.ndarray, v: int) -> PCA:
    """Top-v principal components of the rows of X (mean-centered).

    Signs are fixed so each component's largest-magnitude loading is
    positive; SVD signs are otherwise arbitrary.
    """
    X = X.astype(np.float64)
    mean = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    comps = Vt[:v]
    big = np.abs(comps).argmax(axis=1)
    comps *= np.sign(comps[np.arange(v), big])[:, None]
    explained = s[:v] ** 2 / (s**2).sum()
    return PCA(mean, comps, explained)


def check_same_settings(cfgs: list[Config]) -> None:
    """Runs must differ only in M, so they share the identical D(1)."""
    base = cfgs[0]
    for cfg in cfgs[1:]:
        if not base.same_run_settings(cfg):
            raise SystemExit("runs in the sweep have different configs")


def sweep_pca(sweep: Path, fit: str, v: int) -> Path:
    runs = run_dirs(sweep)
    cfgs = [Config.load_json(r / "config.json") for r in runs]
    check_same_settings(cfgs)
    Ms, steps, preds = [], [], []
    for run, cfg in zip(runs, cfgs):
        s, p = predict_run(run)
        Ms.append(np.full(len(s), cfg.Ms[0]))
        steps.append(s)
        preds.append(p)
    M_col, step_col, X = (
        np.concatenate(Ms),
        np.concatenate(steps),
        np.vstack(preds),
    )

    if fit == "log":
        fit_rows = np.isin(step_col, log_checkpoint_steps(cfgs[0]))
    else:
        fit_rows = np.ones(len(X), dtype=bool)
    pca = fit_pca(X[fit_rows], v)

    out = sweep / "pca.npz"
    np.savez(
        out,
        M=M_col,
        step=step_col,
        pc=pca.project(X),  # (rows, v)
        fit_rows=fit_rows,
        mean=pca.mean,
        components=pca.components,
        explained=pca.explained,
        fit=fit,
    )
    ev = ", ".join(f"{e:.3f}" for e in pca.explained)
    print(f"{len(X)} rows ({fit_rows.sum()} fit), explained: {ev} ({out})")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Joint trajectory PCA.")
    p.add_argument("sweep", type=Path, help="a sweep dir, e.g. runs/x")
    p.add_argument(
        "--fit",
        choices=("all", "log"),
        default="all",
        help="checkpoints the PCA is fit on (all are projected)",
    )
    p.add_argument("--v", type=int, default=4, help="components to keep")
    args = p.parse_args()
    sweep_pca(args.sweep, args.fit, args.v)


if __name__ == "__main__":
    main()
