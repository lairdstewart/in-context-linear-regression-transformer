"""Distance to ridge and dMMSE over training (spec: docs/pca.typ).

Usage: uv run python distance.py runs/<pre> runs/<finetune> [--all-tasks]

Distance is the L2 norm of the difference between two prediction vectors
(B*K entries, the PCA's encoding) on a fixed probe set.

- Pre-training, on D(1): each checkpoint (preds_1.npz, from pca.py) to ridge
  and to dMMSE_M over the pre-training tasks. Saved to <pre>/distance.npz.
- Fine-tuning, on D_new(1) (the first new task, with D(1)'s xs and noise):
  each checkpoint (preds_1new.npz) to ridge, to dMMSE_M over the new tasks,
  and to the same M's pre-training checkpoint at t_crit. Saved to
  <finetune>/distance.npz.

With --all-tasks, instead each run's own M tasks: pre-training on D(M),
fine-tuning on D_new(M) (the M new tasks, D(M)'s xs and noise), to ridge and
dMMSE_M only. Predictions in preds_M.npz / preds_Mnew.npz, distances in
distance_M.npz.

Plot with plot_distance.py.
"""

import sys
from pathlib import Path

import numpy as np
import torch

import data
from config import Config
from eval import run_dirs
from pca import d1_inputs, dmmse_preds, predict_run, ridge_preds
from plot_pca import t_crit_of

NEW_PREDS: str = "preds_1new.npz"
ALL_OUT: str = "distance_M.npz"


def d1_new_inputs(cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """D_new(1) as (xs, ys): D(1)'s generator draws with the first new task,
    so xs and noise equal D(1)'s and only the task differs."""
    new = data.make_new_task_array(cfg)
    xs, ys, _ = data.make_eval_set(cfg, new[:1], 1)
    return xs, ys


def l2(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """L2 distance from each row of X to y."""
    return np.linalg.norm(X.astype(np.float64) - y, axis=1)


def pre_distances(pre: Path) -> Path:
    runs = run_dirs(pre)
    cfg = Config.load_json(runs[0] / "config.json")
    xs, ys = d1_inputs(cfg)
    ridge = ridge_preds(xs, ys, cfg.sigma2)
    tasks = data.make_task_array(cfg)
    out: dict[str, list[np.ndarray]] = {
        "M": [],
        "step": [],
        "ridge": [],
        "dmmse": [],
    }
    for run in runs:
        M = Config.load_json(run / "config.json").Ms[0]
        steps, preds = predict_run(run)
        out["M"].append(np.full(len(steps), M))
        out["step"].append(steps)
        out["ridge"].append(l2(preds, ridge))
        out["dmmse"].append(
            l2(preds, dmmse_preds(xs, ys, tasks[:M], cfg.sigma2))
        )
    path = pre / "distance.npz"
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return path


def ft_distances(pre: Path, ft: Path) -> Path:
    runs = run_dirs(ft)
    cfg = Config.load_json(runs[0] / "config.json")
    xs, ys = d1_new_inputs(cfg)
    ridge = ridge_preds(xs, ys, cfg.sigma2)
    new = data.make_new_task_array(cfg)
    out: dict[str, list[np.ndarray]] = {
        "M": [],
        "step": [],
        "ridge": [],
        "dmmse": [],
        "tcrit": [],
    }
    tcrit_steps = []
    for run in runs:
        M = Config.load_json(run / "config.json").Ms[0]
        steps, preds = predict_run(run, (xs, ys), NEW_PREDS)
        tc = t_crit_of(pre / f"M{M}")
        if tc is None:
            raise SystemExit(f"no t_crit in {pre / f'M{M}' / 'eval.csv'}")
        _, ref = predict_run(pre / f"M{M}", (xs, ys), NEW_PREDS, only=[tc])
        out["M"].append(np.full(len(steps), M))
        out["step"].append(steps)
        out["ridge"].append(l2(preds, ridge))
        out["dmmse"].append(l2(preds, dmmse_preds(xs, ys, new[:M], cfg.sigma2)))
        out["tcrit"].append(l2(preds, ref[0]))
        tcrit_steps.append(tc)
    path = ft / "distance.npz"
    np.savez(
        path,
        pre_tcrit=np.array(tcrit_steps),
        **{k: np.concatenate(v) for k, v in out.items()},
    )
    return path


def dm_inputs(
    cfg: Config, M: int, new: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """D(M), or D_new(M) if `new` (same xs and noise), as (xs, ys, tasks)."""
    arr = data.make_new_task_array(cfg) if new else data.make_task_array(cfg)
    xs, ys, _ = data.make_eval_set(cfg, arr[:M], M)
    return xs, ys, arr[:M]


def all_task_distances(sweep: Path, new: bool) -> Path:
    """Each run on its own D(M) (D_new(M) if `new`): distance of every
    checkpoint to ridge and to dMMSE_M over the same M tasks."""
    out: dict[str, list[np.ndarray]] = {
        "M": [],
        "step": [],
        "ridge": [],
        "dmmse": [],
    }
    for run in run_dirs(sweep):
        cfg = Config.load_json(run / "config.json")
        M = cfg.Ms[0]
        xs, ys, tasks = dm_inputs(cfg, M, new)
        name = "preds_Mnew.npz" if new else "preds_M.npz"
        steps, preds = predict_run(run, (xs, ys), name)
        out["M"].append(np.full(len(steps), M))
        out["step"].append(steps)
        out["ridge"].append(l2(preds, ridge_preds(xs, ys, cfg.sigma2)))
        out["dmmse"].append(l2(preds, dmmse_preds(xs, ys, tasks, cfg.sigma2)))
    path = sweep / ALL_OUT
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return path


def main() -> None:
    pre, ft = Path(sys.argv[1]), Path(sys.argv[2])
    if "--all-tasks" in sys.argv:
        print(all_task_distances(pre, new=False))
        print(all_task_distances(ft, new=True))
        return
    print(pre_distances(pre))
    print(ft_distances(pre, ft))


if __name__ == "__main__":
    main()
