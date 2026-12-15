import dataclasses
import shutil
from pathlib import Path

import pytest
import torch

import data
import train as train_mod
from config import Config
from run import run_sweep, threads_per_worker
from data import train_batch
from train import calc_lr, checkpoint_steps, train


def test_checkpoint_steps() -> None:
    cfg = Config()
    steps = checkpoint_steps(cfg)
    assert steps == sorted(set(steps))
    assert steps[0] == 0 and steps[-1] == cfg.steps
    assert set(range(0, cfg.steps + 1, cfg.linear_ckpt_every)) <= set(steps)
    assert {1, 2, 3} <= set(steps)  # dense early (log-spaced)
    assert len(steps) == 363


def test_checkpoint_steps_carroll() -> None:
    """Carroll A.4: every 100 steps and N = 1000 log-spaced, |C| = 2203."""
    cfg = Config(linear_ckpt_every=100, num_log_ckpts=1000)
    assert len(checkpoint_steps(cfg)) == 2203


def test_lr_schedule() -> None:
    cfg = Config()
    W = cfg.warmup_steps
    assert calc_lr(1, cfg) == 0.0  # Carroll: "from 0"
    assert calc_lr(2, cfg) == pytest.approx(cfg.lr / (W - 1))
    assert calc_lr((W + 1) // 2, cfg) == pytest.approx(cfg.lr / 2, rel=1e-4)
    assert calc_lr(W - 1, cfg) < cfg.lr
    assert calc_lr(W, cfg) == cfg.lr  # peak after the first 50k updates
    assert calc_lr(W + 1, cfg) == cfg.lr  # then constant
    assert calc_lr(cfg.steps, cfg) == cfg.lr


def test_train_batch_depends_only_on_step() -> None:
    cfg = Config()
    tasks = data.make_task_array(cfg)[:64]
    a, b = train_batch(tasks, 7, cfg), train_batch(tasks, 7, cfg)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], train_batch(tasks, 8, cfg)[0])


def read_run(out: Path) -> tuple[str, dict[str, dict[str, torch.Tensor]]]:
    ckpts = {
        p.name: torch.load(p) for p in sorted((out / "checkpoints").iterdir())
    }
    return (out / "loss.csv").read_text(), ckpts


def assert_same_run(a: Path, b: Path) -> None:
    loss_a, ckpts_a = read_run(a)
    loss_b, ckpts_b = read_run(b)
    assert loss_a == loss_b
    assert ckpts_a.keys() == ckpts_b.keys()
    for name in ckpts_a:
        for k in ckpts_a[name]:
            assert torch.equal(ckpts_a[name][k], ckpts_b[name][k]), name


def test_full_run_outputs(tiny_cfg: Config, tmp_path: Path) -> None:
    out = tmp_path / "M4"
    train(tiny_cfg, 4, out, "cpu")
    loss_csv, ckpts = read_run(out)
    assert loss_csv.count("\n") == tiny_cfg.steps + 1  # header + every step
    assert sorted(ckpts) == [
        f"step-{s:06d}.pt" for s in checkpoint_steps(tiny_cfg)
    ]
    assert Config.load_json(out / "config.json").Ms == (4,)
    assert not list(out.rglob("*.tmp"))


def test_loss_decreases(tiny_cfg: Config, tmp_path: Path) -> None:
    cfg = dataclasses.replace(tiny_cfg, steps=200, warmup_steps=20)
    train(cfg, 4, tmp_path / "M4", "cpu")
    losses = [
        float(line.split(",")[2])
        for line in (tmp_path / "M4" / "loss.csv").read_text().split()[1:]
    ]
    assert sum(losses[-20:]) < 0.85 * sum(losses[:20])  # clearly learning


class Interrupt(Exception):
    pass


def test_interrupted_run_resumes_exactly(
    tiny_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train(tiny_cfg, 4, tmp_path / "ref", "cpu")

    real_batch = data.train_batch

    def crashing_batch(tasks, step, cfg):  # type: ignore[no-untyped-def]
        if step == 17:  # after the step-10 save, before the step-20 one
            raise Interrupt
        return real_batch(tasks, step, cfg)

    monkeypatch.setattr(data, "train_batch", crashing_batch)
    with pytest.raises(Interrupt):
        train(tiny_cfg, 4, tmp_path / "resumed", "cpu")
    monkeypatch.setattr(data, "train_batch", real_batch)
    train(tiny_cfg, 4, tmp_path / "resumed", "cpu")

    assert_same_run(tmp_path / "ref", tmp_path / "resumed")


def test_finished_run_is_skipped(tiny_cfg: Config, tmp_path: Path) -> None:
    out = tmp_path / "M4"
    train(tiny_cfg, 4, out, "cpu")
    mtime = (out / "latest.pt").stat().st_mtime_ns
    train(tiny_cfg, 4, out, "cpu")
    assert (out / "latest.pt").stat().st_mtime_ns == mtime


def test_changed_config_refuses_to_resume(
    tiny_cfg: Config, tmp_path: Path
) -> None:
    out = tmp_path / "M4"
    train(tiny_cfg, 4, out, "cpu")
    with pytest.raises(SystemExit):
        train(dataclasses.replace(tiny_cfg, lr=0.001), 4, out, "cpu")


def test_parallel_sweep_matches_sequential(
    tiny_cfg: Config, tmp_path: Path
) -> None:
    run_sweep(tiny_cfg, tmp_path / "par", "cpu", workers=2)
    # On CPU the model's float results depend on the thread count, so match
    # the workers' count. (On GPU, threads only affect exact data generation.)
    threads = torch.get_num_threads()
    torch.set_num_threads(threads_per_worker(2))
    try:
        for M in tiny_cfg.Ms:
            seq = tmp_path / "seq" / f"M{M}"
            train(tiny_cfg, M, seq, "cpu")
            assert_same_run(tmp_path / "par" / f"M{M}", seq)
    finally:
        torch.set_num_threads(threads)


def test_sweep_resumes_after_a_lost_run(
    tiny_cfg: Config, tmp_path: Path
) -> None:
    run_sweep(tiny_cfg, tmp_path, "cpu", workers=2)
    shutil.rmtree(tmp_path / "M8")  # e.g. a run that never started
    run_sweep(tiny_cfg, tmp_path, "cpu", workers=2)
    assert all(
        train_mod.is_finished(tiny_cfg, tmp_path / f"M{M}") for M in (4, 8)
    )


def finetune_cfg(tiny_cfg: Config, **kw: object) -> Config:
    return dataclasses.replace(
        tiny_cfg, finetune_from="pre", seed_train=6, **kw  # type: ignore[arg-type]
    )


def test_finetune_starts_from_pretrained(
    tiny_cfg: Config, tmp_path: Path
) -> None:
    train(tiny_cfg, 4, tmp_path / "pre" / "M4", "cpu")
    cfg = finetune_cfg(tiny_cfg)
    train(cfg, 4, tmp_path / "ft" / "M4", "cpu")
    final = torch.load(
        tmp_path
        / "pre"
        / "M4"
        / "checkpoints"
        / f"step-{tiny_cfg.steps:06d}.pt"
    )
    start = torch.load(
        tmp_path / "ft" / "M4" / "checkpoints" / "step-000000.pt"
    )
    assert all(torch.equal(final[k], start[k]) for k in final)
    new = data.training_tasks(cfg, 4)
    assert new.shape == (4, cfg.d)
    assert not torch.equal(new, data.training_tasks(tiny_cfg, 4))


def test_plateau_stopping(tiny_cfg: Config, tmp_path: Path) -> None:
    train(tiny_cfg, 4, tmp_path / "pre" / "M4", "cpu")
    # A huge tolerance stops at the first check: warmup + 2 windows.
    cfg = finetune_cfg(
        tiny_cfg,
        plateau_window=100,
        plateau_tol=10.0,
        max_steps=1000,
        resume_every=100,
        warmup_steps=10,
        steps=100,
    )
    out = tmp_path / "ft" / "M4"
    train(cfg, 4, out, "cpu")
    assert torch.load(out / "latest.pt")["step"] == 300
    assert train_mod.is_finished(cfg, out)
    assert (out / "loss_inf.csv").read_text().count("\n") == 1 + 3
    assert (out / "checkpoints" / "step-000300.pt").exists()
    # A zero tolerance never stops before max_steps.
    cfg0 = dataclasses.replace(cfg, plateau_tol=0.0, max_steps=400)
    out0 = tmp_path / "ft0" / "M4"
    train(cfg0, 4, out0, "cpu")
    assert torch.load(out0 / "latest.pt")["step"] == 400
