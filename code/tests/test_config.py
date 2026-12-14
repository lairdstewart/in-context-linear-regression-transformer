import dataclasses
from pathlib import Path
from typing import Any

import pytest

from config import Config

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
