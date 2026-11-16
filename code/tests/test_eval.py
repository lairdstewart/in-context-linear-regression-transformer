from pathlib import Path

import numpy as np

import eval as eval_mod
from config import Config
from train import checkpoint_steps, train


def test_t_crit_recovers_known_minimum() -> None:
    rng = np.random.default_rng(0)
    steps = np.unique(np.logspace(0, 5, 400).astype(int))
    true = (np.log10(steps) - 3.0) ** 2 + 1.0  # minimum at step 1000
    noisy = true + rng.normal(0, 0.3, len(steps))
    tc = eval_mod.t_crit(np.concatenate([[0], steps]), np.r_[0.0, noisy])
    assert tc is not None and abs(np.log10(tc) - 3.0) < 0.1


def test_eval_run(tiny_cfg: Config, tmp_path: Path) -> None:
    out = tmp_path / "M4"
    train(tiny_cfg, 4, out, "cpu")
    csv = out / "eval.csv"

    eval_mod.eval_run(out)
    text = csv.read_text()
    lines = text.splitlines()
    assert len(lines) == 1 + len(checkpoint_steps(tiny_cfg))
    assert sum(l.endswith(",1") for l in lines[1:]) == 1  # one t_crit

    eval_mod.eval_run(out)  # rerun: nothing new
    assert csv.read_text() == text

    csv.write_text("\n".join(lines[:3] + lines[4:]) + "\n")  # drop a row
    eval_mod.eval_run(out)
    assert csv.read_text() == text


def test_run_dirs(tiny_cfg: Config, tmp_path: Path) -> None:
    for M in (8, 4):
        (tmp_path / f"M{M}").mkdir()
        tiny_cfg.save_json(tmp_path / f"M{M}" / "config.json")
    assert eval_mod.run_dirs(tmp_path) == [tmp_path / "M4", tmp_path / "M8"]
    assert eval_mod.run_dirs(tmp_path / "M4") == [tmp_path / "M4"]
