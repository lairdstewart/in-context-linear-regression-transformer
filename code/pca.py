"""Joint trajectory PCA over a sweep (spec: docs/pca.typ).

Usage: uv run python pca.py runs/<name> [--fit all|log] [--v 4]
       uv run python pca.py runs/<name> --project runs/<finetune name>

1. Per run: predictions of every checkpoint on D(1), saved to
   <run>/preds_1.npz (steps, preds of shape (checkpoints, B*K)). Rerun-safe
   like eval.py: only checkpoints not in the file are computed.
2. Per sweep: stack all runs' rows, fit PCA on the rows chosen by --fit
   (all checkpoints, or only the log-spaced ones), project every row, and save
   runs/<name>/pca.npz. Plot with plot_pca.py.
3. With --project: project every checkpoint of another sweep (the fine-tuning
   runs) onto that basis without refitting, and save
   runs/<finetune name>/pca_projected.npz. Plot with plot_pca_finetune.py.

Both files also hold each row's residual (fraction of its centered feature
vector outside the kept PCs), the projections of the ridge and dMMSE_M
predictors on D(1) (Carroll Sec. 4.2; not part of the fit), and each row's RMS
distance to those predictors in the full feature space.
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


def predict_run(
    run: Path,
    inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    name: str = "preds_1.npz",
    only: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predictions on D(1) for every checkpoint of `run`, cached in
    preds_1.npz. Returns steps (n,) and preds (n, B*K), sorted by step.

    Row layout: sequence-major, i.e. preds[i, b*K + k] = yhat_{k+1} of
    sequence b.

    `inputs` (xs, ys) and `name` replace D(1) and the cache file; `only`
    restricts to those checkpoint steps.
    """
    cfg = Config.load_json(run / "config.json")
    path = run / name
    rows = read_preds(path)
    todo = [
        p
        for p in sorted((run / "checkpoints").glob("step-*.pt"), key=ckpt_step)
        if ckpt_step(p) not in rows and (only is None or ckpt_step(p) in only)
    ]
    if todo:
        xs, ys = d1_inputs(cfg) if inputs is None else inputs
        model = make_model(cfg).eval()  # CPU, as in eval.py
        for p in tqdm(todo, desc=f"M={cfg.Ms[0]}", dynamic_ncols=True):
            model.load_state_dict(torch.load(p, map_location="cpu"))
            with torch.no_grad():
                rows[ckpt_step(p)] = model(xs, ys).reshape(-1).numpy()
    steps = np.array(sorted(s for s in rows if only is None or s in only))
    preds = np.stack([rows[s] for s in steps]).astype(np.float32)
    if todo:
        all_steps = np.array(sorted(rows))
        np.savez(
            path,
            steps=all_steps,
            preds=np.stack([rows[s] for s in all_steps]).astype(np.float32),
        )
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


def residual(pca: PCA, X: np.ndarray) -> np.ndarray:
    """Fraction of each row's squared norm, after centering with the fit's
    mean, that lies outside the top-v components."""
    Xc = X.astype(np.float64) - pca.mean
    total = (Xc**2).sum(axis=1)
    inside = (pca.project(X) ** 2).sum(axis=1)
    return 1 - inside / total


def ridge_preds(
    xs: torch.Tensor, ys: torch.Tensor, sigma2: float
) -> np.ndarray:
    """Ridge (Carroll eq. 5) on every prefix, as one row like predict_run's:
    yhat_k = x_k . (X^T X + sigma2 I)^-1 X^T Y over the first k-1 examples."""
    B, K, d = xs.shape
    xs, ys = xs.double(), ys.double()
    out = torch.zeros(B, K, dtype=torch.float64)
    for k in range(1, K):
        X, Y = xs[:, :k], ys[:, :k]
        A = X.transpose(1, 2) @ X + sigma2 * torch.eye(d, dtype=torch.float64)
        t = torch.linalg.solve(A, X.transpose(1, 2) @ Y)  # (B, d, 1)
        out[:, k] = (xs[:, k : k + 1] @ t)[:, 0, 0]
    return out.reshape(-1).numpy()


def dmmse_preds(
    xs: torch.Tensor, ys: torch.Tensor, tasks: torch.Tensor, sigma2: float
) -> np.ndarray:
    """dMMSE over `tasks` (Carroll eq. 4) on every prefix: the posterior mean
    task under a uniform prior on `tasks`, dotted with x_k."""
    xs, ys, tasks = xs.double(), ys.double(), tasks.double()
    proj = xs @ tasks.T  # (B, K, M): x_j . t_m
    sq = (ys - proj) ** 2  # (B, K, M)
    before = torch.cumsum(sq, dim=1) - sq  # errors on examples 1..k-1
    w = torch.softmax(-before / (2 * sigma2), dim=2)
    return (w * proj).sum(dim=2).reshape(-1).numpy()


def baselines(cfg: Config, Ms: list[int]) -> dict[str, np.ndarray]:
    """Rows for ridge and, per M, dMMSE_M over the pre-training tasks
    ("dmmse_M") and, where cfg fine-tunes, over the new tasks ("dmmse_new_M").
    """
    xs, ys = d1_inputs(cfg)
    rows = {"ridge": ridge_preds(xs, ys, cfg.sigma2)}
    old = data.make_task_array(cfg)
    new = data.make_new_task_array(cfg) if cfg.finetune_from else None
    for M in Ms:
        rows[f"dmmse_{M}"] = dmmse_preds(xs, ys, old[:M], cfg.sigma2)
        if new is not None:
            rows[f"dmmse_new_{M}"] = dmmse_preds(xs, ys, new[:M], cfg.sigma2)
    return rows


def project_baselines(
    pca: PCA, rows: dict[str, np.ndarray], X: np.ndarray
) -> dict[str, np.ndarray]:
    """{"base_names", "base_pc", "base_residual", "base_dist"} for np.savez.
    base_dist[i, j] is the RMS difference between checkpoint row X[i] and
    baseline j over all B*K predictions, measured in the full feature space
    (not the PCs)."""
    names = sorted(rows)
    Y = np.stack([rows[n] for n in names])
    X = X.astype(np.float64)
    sq = (X**2).sum(1)[:, None] + (Y**2).sum(1)[None] - 2 * X @ Y.T
    return {
        "base_names": np.array(names),
        "base_pc": pca.project(Y),
        "base_residual": residual(pca, Y),
        "base_dist": np.sqrt(np.maximum(sq, 0) / X.shape[1]),
    }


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
        residual=residual(pca, X),
        fit_rows=fit_rows,
        mean=pca.mean,
        components=pca.components,
        explained=pca.explained,
        fit=fit,
        **project_baselines(
            pca, baselines(cfgs[0], [c.Ms[0] for c in cfgs]), X
        ),
    )
    ev = ", ".join(f"{e:.3f}" for e in pca.explained)
    print(f"{len(X)} rows ({fit_rows.sum()} fit), explained: {ev} ({out})")
    return out


def load_pca(path: Path) -> PCA:
    f = np.load(path)
    return PCA(f["mean"], f["components"], f["explained"])


def project_sweep(sweep: Path, other: Path) -> Path:
    """Project every checkpoint of the runs in `other` onto the PCA basis in
    sweep/pca.npz (no refit). The runs must share sweep's D(1)."""
    pca = load_pca(sweep / "pca.npz")
    base_cfg = Config.load_json(run_dirs(sweep)[0] / "config.json")
    xs0, ys0 = d1_inputs(base_cfg)
    runs = run_dirs(other)
    cfgs = [Config.load_json(r / "config.json") for r in runs]
    Ms, steps, pcs, res, preds = [], [], [], [], []
    for run, cfg in zip(runs, cfgs):
        xs, ys = d1_inputs(cfg)
        if not (torch.equal(xs, xs0) and torch.equal(ys, ys0)):
            raise SystemExit(f"{run} has a different D(1) from {sweep}")
        s, p = predict_run(run)
        Ms.append(np.full(len(s), cfg.Ms[0]))
        steps.append(s)
        pcs.append(pca.project(p))
        res.append(residual(pca, p))
        preds.append(p)
    out = other / "pca_projected.npz"
    np.savez(
        out,
        M=np.concatenate(Ms),
        step=np.concatenate(steps),
        pc=np.vstack(pcs),
        residual=np.concatenate(res),
        explained=pca.explained,
        basis=str(sweep),
        **project_baselines(
            pca, baselines(cfgs[0], [c.Ms[0] for c in cfgs]), np.vstack(preds)
        ),
    )
    print(f"{sum(map(len, steps))} rows projected onto {sweep} ({out})")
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
    p.add_argument(
        "--project",
        type=Path,
        help="instead of fitting, project this sweep onto sweep/pca.npz",
    )
    args = p.parse_args()
    if args.project:
        project_sweep(args.sweep, args.project)
    else:
        sweep_pca(args.sweep, args.fit, args.v)


if __name__ == "__main__":
    main()
