"""
In-context linear regression data (spec: docs/main.typ).

All randomness goes through an explicit `torch.Generator`. Everything is
generated on CPU so results don't depend on the training device. Nothing is
stored on disk: the task array (1 MB) and eval sets (0.3 MB each) are rebuilt
from their seeds in milliseconds.
"""

import torch

from config import Config
from rng import make_generator


def sample_task_array(
    gen: torch.Generator, num_tasks: int, d: int
) -> torch.Tensor:
    """Master task array, shape (num_tasks, d), rows i.i.d. N(0, I).

    T_M is its first M rows.
    """
    return torch.randn(num_tasks, d, generator=gen)


def sample_batch(
    tasks: torch.Tensor | None,
    batch_size: int,
    gen: torch.Generator,
    k: int,
    d: int,
    sigma2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a batch of sequences.

    tasks: (M, d) task set; each sequence gets a task drawn uniformly with
        replacement from it. None means a fresh N(0, I) task per sequence
        (M = infinity).

    Returns xs (B, k, d), ys (B, k, 1), ws (B, d).

    Draw order from `gen` (fixed, so results are reproducible): task indices
    (or tasks, if M = infinity), then xs, then noise.
    """
    if tasks is None:
        ws = torch.randn(batch_size, d, generator=gen)
    else:
        idx = torch.randint(len(tasks), (batch_size,), generator=gen)
        ws = tasks[idx]
    xs = torch.randn(batch_size, k, d, generator=gen)
    noise = torch.randn(batch_size, k, 1, generator=gen) * sigma2**0.5
    ys = xs @ ws.unsqueeze(-1) + noise  # B k d @ B d 1 -> B k 1
    return xs, ys, ws


def make_task_array(cfg: Config) -> torch.Tensor:
    gen = make_generator(cfg.seed_tasks)
    return sample_task_array(gen, cfg.num_tasks_max, cfg.d)


def make_new_task_array(cfg: Config) -> torch.Tensor:
    """Master array of the new tasks used for fine-tuning (same law as
    make_task_array, independent seed)."""
    gen = make_generator(cfg.seed_new_tasks)
    return sample_task_array(gen, cfg.num_tasks_max, cfg.d)


def training_tasks(cfg: Config, M: int) -> torch.Tensor:
    """The M tasks a run trains on: the first M rows of the new task array
    when fine-tuning, else of the master task array (T_M)."""
    if cfg.finetune_from:
        return make_new_task_array(cfg)[:M]
    return make_task_array(cfg)[:M]


def train_batch(
    tasks: torch.Tensor | None, step: int, cfg: Config
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training batch for optimizer update `step` (1-indexed).

    Depends only on (cfg.seed_train, step), so resuming reproduces the same
    data.
    """
    gen = make_generator(cfg.seed_train, step)
    xs, ys, _ = sample_batch(
        tasks, cfg.batch_size, gen, cfg.k, cfg.d, cfg.sigma2
    )
    return xs, ys


def make_eval_set(
    cfg: Config, tasks: torch.Tensor | None, key: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed eval set of cfg.eval_size sequences: xs, ys, ws.

    tasks: as in sample_batch (None = fresh tasks, D(inf)).
    key: mixed into cfg.seed_eval. Use M for D(M) (so D(1) is key 1) and 0
        for D(inf).
    """
    gen = make_generator(cfg.seed_eval, key)
    return sample_batch(tasks, cfg.eval_size, gen, cfg.k, cfg.d, cfg.sigma2)


def make_eval_sets(
    cfg: Config, M: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{"1": D(1), "M": D(M), "inf": D(inf)} as (xs, ys).

    D(1) and D(M) use the master task array, so a fine-tuning run is scored
    on the same sets as its pre-training run. Fine-tuning runs also get
    "M_new": D(M) on the new tasks, with the same xs and noise as D(M).
    """
    tasks = make_task_array(cfg)
    sets = {
        "1": make_eval_set(cfg, tasks[:1], 1),
        "M": make_eval_set(cfg, tasks[:M], M),
        "inf": make_eval_set(cfg, None, 0),
    }
    if cfg.finetune_from:
        new = make_new_task_array(cfg)[:M]
        sets["M_new"] = make_eval_set(cfg, new, M)
    return {name: (xs, ys) for name, (xs, ys, _) in sets.items()}
