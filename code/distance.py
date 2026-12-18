"""Distance to ridge and dMMSE over training (spec: docs/pca.typ).

Usage: uv run python distance.py runs/<pre> runs/<finetune> [--all-tasks|--inf]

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
distance_M.npz. With --inf, the same on D(inf) (one set for every run;
preds_inf.npz, distance_inf.npz), dMMSE_M over the pre-training tasks for
pre-training and over the new tasks for fine-tuning.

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
    cfg: Config, M: int, new: bool, probe: str = "M"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(xs, ys, tasks): the run's M tasks (the new ones if `new`) and, for
    probe "M", D(M) on them (D_new(M): same xs and noise), or for probe
    "inf", D(inf), the same set for every run."""
    arr = data.make_new_task_array(cfg) if new else data.make_task_array(cfg)
    if probe == "inf":
        xs, ys, _ = data.make_eval_set(cfg, None, 0)
    else:
        xs, ys, _ = data.make_eval_set(cfg, arr[:M], M)
    return xs, ys, arr[:M]


def preds_name(new: bool, probe: str) -> str:
    if probe == "inf":
        return "preds_inf.npz"
    return "preds_Mnew.npz" if new else "preds_M.npz"


def all_task_distances(sweep: Path, new: bool, probe: str = "M") -> Path:
    """Distance of every checkpoint to ridge and to dMMSE_M over the run's
    own M tasks (the new ones if `new`), on D(M) / D_new(M) (probe "M") or on
    D(inf) (probe "inf"). Saved to distance_M.npz or distance_inf.npz."""
    out: dict[str, list[np.ndarray]] = {
        "M": [],
        "step": [],
        "ridge": [],
        "dmmse": [],
    }
    for run in run_dirs(sweep):
        cfg = Config.load_json(run / "config.json")
        M = cfg.Ms[0]
        xs, ys, tasks = dm_inputs(cfg, M, new, probe)
        steps, preds = predict_run(run, (xs, ys), preds_name(new, probe))
        out["M"].append(np.full(len(steps), M))
        out["step"].append(steps)
        out["ridge"].append(l2(preds, ridge_preds(xs, ys, cfg.sigma2)))
        out["dmmse"].append(l2(preds, dmmse_preds(xs, ys, tasks, cfg.sigma2)))
    path = sweep / f"distance_{probe}.npz"
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    return path


def main() -> None:
    pre, ft = Path(sys.argv[1]), Path(sys.argv[2])
    for flag, probe in (("--all-tasks", "M"), ("--inf", "inf")):
        if flag in sys.argv:
            print(all_task_distances(pre, False, probe))
            print(all_task_distances(ft, True, probe))
            return
    print(pre_distances(pre))
    print(ft_distances(pre, ft))


if __name__ == "__main__":
    main()
