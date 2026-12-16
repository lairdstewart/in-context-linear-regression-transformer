from pathlib import Path

import numpy as np
import torch

import pca as pca_mod
from config import Config
from eval import eval_run
from model import make_model
from run import run_sweep
from train import checkpoint_steps, log_checkpoint_steps


def test_fit_pca_recovers_planted_directions() -> None:
    rng = np.random.default_rng(0)
    n, dim = 200, 50
    u1, u2 = np.eye(dim)[3], np.eye(dim)[7]
    X = (
        5.0
        + 10 * rng.normal(size=(n, 1)) * u1
        + 3 * rng.normal(size=(n, 1)) * u2
        + 0.01 * rng.normal(size=(n, dim))
    )
    p = pca_mod.fit_pca(X, 2)
    assert abs(p.components[0] @ u1) > 0.999
    assert abs(p.components[1] @ u2) > 0.999
    assert (p.components.max(axis=1) > 0).all()  # sign convention
    assert p.explained[0] > p.explained[1] > 0
    proj = p.project(X)
    assert np.allclose(proj.mean(axis=0), 0, atol=1e-9)  # centered


def test_predict_run_matches_model_and_is_cached(
    tiny_cfg: Config, tmp_path: Path
) -> None:
    run_sweep(tiny_cfg, tmp_path, "cpu", workers=1)
    run = tmp_path / "M4"
    steps, preds = pca_mod.predict_run(run)
    assert steps.tolist() == checkpoint_steps(tiny_cfg)
    assert preds.shape == (len(steps), tiny_cfg.eval_size * tiny_cfg.k)

    # row for step T equals the model's output on D(1), sequence-major
    cfg = Config.load_json(run / "config.json")
    model = make_model(cfg).eval()
    T = tiny_cfg.steps
    model.load_state_dict(torch.load(run / "checkpoints" / f"step-{T:06d}.pt"))
    xs, ys = pca_mod.d1_inputs(cfg)
    with torch.no_grad():
        yhat = model(xs, ys)[:, :, 0].numpy()
    assert np.allclose(preds[-1].reshape(len(xs), cfg.k), yhat, atol=1e-6)

    # D(1) here is the same set eval.py scores as loss_1
    eval_run(run)
    loss_1 = float(np.genfromtxt(run / "eval.csv", delimiter=",")[-1, 1])
    ys_np = ys[:, :, 0].numpy()
    assert np.isclose(((yhat - ys_np) ** 2).mean(), loss_1, rtol=1e-5)

    mtime = (run / "preds_1.npz").stat().st_mtime_ns
    steps2, preds2 = pca_mod.predict_run(run)  # rerun: nothing new
    assert (run / "preds_1.npz").stat().st_mtime_ns == mtime
    assert np.array_equal(preds, preds2) and np.array_equal(steps, steps2)


def test_sweep_pca(tiny_cfg: Config, tmp_path: Path) -> None:
    run_sweep(tiny_cfg, tmp_path, "cpu", workers=1)
    n = len(checkpoint_steps(tiny_cfg))

    f = np.load(pca_mod.sweep_pca(tmp_path, "all", 3))
    assert f["pc"].shape == (2 * n, 3)
    assert sorted(set(f["M"].tolist())) == [4, 8]
    assert f["fit_rows"].all()

    f = np.load(pca_mod.sweep_pca(tmp_path, "log", 3))
    log = set(log_checkpoint_steps(tiny_cfg))
    assert set(f["step"][f["fit_rows"]].tolist()) == log
    assert f["fit_rows"].sum() == 2 * len(log)


def test_ridge_and_dmmse_preds() -> None:
    import data

    gen = torch.Generator().manual_seed(0)
    tasks = data.sample_task_array(gen, 5, 3)
    xs, ys, _ = data.sample_batch(tasks, 4, gen, 6, 3, 0.25)

    r = pca_mod.ridge_preds(xs, ys, 0.25).reshape(4, 6)
    assert np.allclose(r[:, 0], 0)  # no examples: prior mean
    X, Y = xs[1, :3].double().numpy(), ys[1, :3, 0].double().numpy()
    t = np.linalg.solve(X.T @ X + 0.25 * np.eye(3), X.T @ Y)
    assert np.isclose(r[1, 3], xs[1, 3].double().numpy() @ t)

    # one task: dMMSE predicts with that task at every position
    one = pca_mod.dmmse_preds(xs, ys, tasks[:1], 0.25).reshape(4, 6)
    exact = (xs.double() @ tasks[0].double()).numpy()
    assert np.allclose(one, exact)
    # no examples: the mean task
    m = pca_mod.dmmse_preds(xs, ys, tasks, 0.25).reshape(4, 6)
    mean = (xs[:, 0].double() @ tasks.double().mean(0)).numpy()
    assert np.allclose(m[:, 0], mean)


def test_project_sweep(tiny_cfg: Config, tmp_path: Path) -> None:
    import dataclasses

    from train import train

    pre, ft = tmp_path / "pre", tmp_path / "ft"
    run_sweep(tiny_cfg, pre, "cpu", workers=1)
    fit = np.load(pca_mod.sweep_pca(pre, "all", 2))
    assert ((fit["residual"] >= -1e-9) & (fit["residual"] <= 1)).all()
    assert "ridge" in fit["base_names"] and "dmmse_4" in fit["base_names"]

    cfg = dataclasses.replace(tiny_cfg, finetune_from=str(pre), seed_train=6)
    train(cfg, 4, ft / "M4", "cpu")
    f = np.load(pca_mod.project_sweep(pre, ft))
    assert f["pc"].shape == (len(f["step"]), 2)
    assert "dmmse_new_4" in f["base_names"]
    # fine-tuning step 0 is pre-training's final checkpoint: same point
    last = (fit["M"] == 4) & (fit["step"] == tiny_cfg.steps)
    first = f["step"] == 0
    assert np.allclose(f["pc"][first], fit["pc"][last], atol=1e-5)
    assert np.allclose(f["residual"][first], fit["residual"][last], atol=1e-5)


def test_base_dist() -> None:
    p = pca_mod.fit_pca(np.random.default_rng(0).normal(size=(20, 6)), 2)
    X = np.zeros((2, 6))
    X[1] = 2.0
    out = pca_mod.project_baselines(p, {"a": np.ones(6)}, X)
    assert np.allclose(out["base_dist"][:, 0], [1.0, 1.0])
