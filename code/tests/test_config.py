import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from config import Config
from model import make_model
from train import checkpoint_steps

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.toml"))


def test_override_and_tuples() -> None:
    cfg = Config.from_dict({"Ms": [4, 8], "lr": 0.001})
    assert cfg.Ms == (4, 8) and cfg.lr == 0.001
    assert cfg.betas == Config().betas  # untouched default


@pytest.mark.parametrize(
    "bad",
    [
        {"stepz": 1},
        {"Ms": []},
        {"Ms": [0]},
        {"Ms": [2**15 + 1]},
        {"warmup_steps": 1},
        {"num_log_ckpts": 1},
    ],
)
def test_invalid_configs_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Config.from_dict(bad)


def test_json_round_trip(tmp_path: Path) -> None:
    cfg = Config(Ms=(4, 8), betas=(0.8, 0.99))
    cfg.save_json(tmp_path / "c.json")
    assert Config.load_json(tmp_path / "c.json") == cfg


def test_same_run_settings_ignores_only_Ms() -> None:
    cfg = Config(Ms=(64,))
    assert cfg.same_run_settings(Config(Ms=(64, 128)))
    assert not cfg.same_run_settings(dataclasses.replace(cfg, lr=0.001))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_files_parse(path: Path) -> None:
    Config.from_toml(path)


def test_load_json_legacy_log_ckpts(tmp_path: Path) -> None:
    """Old runs stored log_ckpts_per_decade; 50 per decade at T = 150k is
    the same schedule as N = 260."""
    d = dataclasses.asdict(Config())
    del d["num_log_ckpts"]
    d["log_ckpts_per_decade"] = 50
    (tmp_path / "c.json").write_text(json.dumps(d))
    assert Config.load_json(tmp_path / "c.json") == Config(num_log_ckpts=260)


def test_full_model_config() -> None:
    """configs/full-model.toml is Carroll's 2.65M model and checkpoints."""
    path = Path(__file__).parent.parent / "configs" / "full-model.toml"
    cfg = Config.from_toml(path)
    n = sum(p.numel() for p in make_model(cfg).parameters())
    assert n == 2_654_217
    assert len(checkpoint_steps(cfg)) == 2203
