import dataclasses
from pathlib import Path

import numpy as np
import torch

import data
import distance
from config import Config
from eval import eval_run
from plot_pca import t_crit_of
from run import run_sweep
from train import train


def test_d1_new_inputs_share_xs_and_noise(tiny_cfg: Config) -> None:
    cfg = dataclasses.replace(tiny_cfg, finetune_from="x", seed_train=6)
    xs, ys = distance.d1_new_inputs(cfg)
    old = data.make_eval_set(cfg, data.make_task_array(cfg)[:1], 1)
    new_task = data.make_new_task_array(cfg)[0]
    assert torch.equal(xs, old[0])
    noise_old = old[1] - xs @ old[2].unsqueeze(-1)
    noise_new = ys - xs @ new_task.unsqueeze(-1)
    assert torch.allclose(noise_old, noise_new, atol=1e-5)


def test_distances(tiny_cfg: Config, tmp_path: Path) -> None:
    pre, ft = tmp_path / "pre", tmp_path / "ft"
    run_sweep(tiny_cfg, pre, "cpu", workers=1)
    for M in tiny_cfg.Ms:
        eval_run(pre / f"M{M}")
    cfg = dataclasses.replace(tiny_cfg, finetune_from=str(pre), seed_train=6)
    for M in tiny_cfg.Ms:
        train(cfg, M, ft / f"M{M}", "cpu")

    p = np.load(distance.pre_distances(pre))
    assert sorted(set(p["M"].tolist())) == [4, 8]
    assert (p["ridge"] > 0).all() and (p["dmmse"] > 0).all()

    f = np.load(distance.ft_distances(pre, ft))
    assert (f["ridge"] > 0).all() and (f["tcrit"] >= 0).all()
    for M, tc in zip(tiny_cfg.Ms, f["pre_tcrit"]):
        assert tc == t_crit_of(pre / f"M{M}")
        # fine-tuning step 0 is pre-training's final checkpoint
        if tc == tiny_cfg.steps:
            row = (f["M"] == M) & (f["step"] == 0)
            assert np.allclose(f["tcrit"][row], 0, atol=1e-4)


def test_l2() -> None:
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert np.allclose(distance.l2(X, np.zeros(2)), [0.0, 5.0])


def test_all_task_distances(tiny_cfg: Config, tmp_path: Path) -> None:
    pre, ft = tmp_path / "pre", tmp_path / "ft"
    run_sweep(tiny_cfg, pre, "cpu", workers=1)
    cfg = dataclasses.replace(tiny_cfg, finetune_from=str(pre), seed_train=6)
    train(cfg, 4, ft / "M4", "cpu")

    p = np.load(distance.all_task_distances(pre, new=False))
    assert sorted(set(p["M"].tolist())) == [4, 8]
    f = np.load(distance.all_task_distances(ft, new=True))
    assert (f["ridge"] > 0).all() and (f["dmmse"] > 0).all()

    xs, ys, tasks = distance.dm_inputs(cfg, 4, new=True)
    old = data.make_eval_set(cfg, data.make_task_array(cfg)[:4], 4)
    assert torch.equal(xs, old[0])
    assert torch.equal(tasks, data.make_new_task_array(cfg)[:4])


def test_inf_probe_same_set_for_pre_and_ft(tiny_cfg: Config) -> None:
    cfg = dataclasses.replace(tiny_cfg, finetune_from="x", seed_train=6)
    a = distance.dm_inputs(tiny_cfg, 4, False, "inf")
    b = distance.dm_inputs(cfg, 4, True, "inf")
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(b[2], data.make_new_task_array(cfg)[:4])
    assert torch.equal(a[2], data.make_task_array(tiny_cfg)[:4])
