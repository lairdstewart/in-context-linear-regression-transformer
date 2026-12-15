"""
Run configuration (spec: docs/main.typ).

All defaults live in `Config`. A TOML file in configs/ overrides any of them;
code receives the resulting `Config` as an argument.
"""

import dataclasses
import json
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    Ms: tuple[int, ...] = (64,)  # task diversities; one run per M

    # Data
    d: int = 8  # task dimension
    k: int = 16  # in-context examples per sequence
    sigma2: float = 0.125  # label noise variance
    num_tasks_max: int = 2**15  # rows in the master task array
    eval_size: int = 512  # sequences in each eval set (D(1), D(M), D(inf))

    # Seeds
    seed_init: int = 1  # model init
    seed_tasks: int = 2  # master task array
    seed_train: int = 3  # training batches (mixed with the step number)
    seed_eval: int = 4  # eval sets (mixed with a per-set key)

    # Model (172k)
    num_layers: int = 2
    num_heads: int = 4
    d_embed: int = 128
    d_mlp: int = 128

    # Training
    steps: int = 150_000  # T
    batch_size: int = 1024
    lr: float = 0.003  # max learning rate eta
    warmup_steps: int = 50_000
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    # Checkpoints
    num_log_ckpts: int = 260  # N: floor(T^(j/(N-1))), j = 0..N-1
    linear_ckpt_every: int = 1000
    resume_every: int = 1000  # how often latest.pt is overwritten

    # Fine-tuning (off when finetune_from is ""): start from the final
    # checkpoint of runs/<finetune_from>/M{M} and train on M new tasks.
    finetune_from: str = ""
    seed_new_tasks: int = 5  # master array of new tasks

    # Plateau stopping (off when plateau_window is 0): from step
    # warmup_steps + 2 * plateau_window on, every plateau_window steps, stop
    # once the mean training loss and the mean D(inf) loss over the last
    # window are both within plateau_tol (relative) of the window before.
    # Stop at max_steps regardless. `steps` then only sets the log-spaced
    # checkpoints.
    plateau_window: int = 0
    plateau_tol: float = 0.01
    max_steps: int = 0

    def __post_init__(self) -> None:
        if not self.Ms:
            raise ValueError("Ms is empty")
        for M in self.Ms:
            if not 1 <= M <= self.num_tasks_max:
                raise ValueError(f"M={M} not in [1, {self.num_tasks_max}]")
        if self.warmup_steps < 2:
            raise ValueError("warmup_steps must be at least 2")
        if self.num_log_ckpts < 2:
            raise ValueError("num_log_ckpts must be at least 2")
        if self.plateau_window:
            if self.plateau_window % self.resume_every:
                raise ValueError(
                    "plateau_window must be a multiple of resume_every"
                )
            if self.plateau_window % 100:
                raise ValueError("plateau_window must be a multiple of 100")
            if self.max_steps < self.steps:
                raise ValueError("max_steps must be at least steps")

    @property
    def last_step(self) -> int:
        """The step at which training stops at the latest."""
        return self.max_steps if self.plateau_window else self.steps

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        """Override defaults with `d`. Unknown keys are an error."""
        fields = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - fields
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        return cls(**d)

    @classmethod
    def from_toml(cls, path: Path) -> "Config":
        with path.open("rb") as f:
            return cls.from_dict(tomllib.load(f))

    def save_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load_json(cls, path: Path) -> "Config":
        d = json.loads(path.read_text())
        if "log_ckpts_per_decade" in d:  # runs saved before num_log_ckpts
            per_decade = d.pop("log_ckpts_per_decade")
            steps = d.get("steps", cls.steps)
            d["num_log_ckpts"] = round(per_decade * math.log10(steps)) + 1
        return cls.from_dict(d)

    def same_run_settings(self, other: "Config") -> bool:
        """Equal apart from Ms, so adding an M doesn't block resuming the
        others."""
        return dataclasses.replace(self, Ms=other.Ms) == other
