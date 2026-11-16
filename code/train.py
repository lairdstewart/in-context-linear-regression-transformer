"""
Train the in-context regression model on q_M(S), one run per M in a config
(spec: progress-check/progress-check.typ).

`train` trains one run; run.py runs all Ms of a config. Rerunning resumes
unfinished runs and skips finished ones. It refuses to resume a run whose
config has changed.

Outputs in runs/<config name>/M{M}/:
    config.json                 the Config of this run (Ms = just this M)
    checkpoints/step-XXXXXX.pt  model state_dict after XXXXXX updates
    latest.pt                   model + optimizer + step, for resuming
    loss.csv                    step, lr, training loss (every update)
"""

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

import data
from config import Config
from model import InContextRegressionTransformer, make_model
from rng import make_generator


def train_batch(
    tasks: torch.Tensor | None, step: int, cfg: Config
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training batch for optimizer update `step` (1-indexed).

    Depends only on (cfg.seed_train, step), so resuming reproduces the same
    data.
    """
    gen = make_generator(cfg.seed_train, step)
    xs, ys, _ = data.sample_batch(
        tasks, cfg.batch_size, gen, cfg.k, cfg.d, cfg.sigma2
    )
    return xs, ys


def checkpoint_steps(cfg: Config) -> list[int]:
    """Log-spaced steps (~cfg.log_ckpts_per_decade per decade), every
    cfg.linear_ckpt_every steps, and 0 and T."""
    T = cfg.steps
    n = round(cfg.log_ckpts_per_decade * math.log10(T)) + 1
    log_steps = {math.floor(T ** (j / (n - 1))) for j in range(n)}
    lin_steps = set(range(0, T + 1, cfg.linear_ckpt_every))
    return sorted(log_steps | lin_steps | {0, T})


def lr_at(update: int, cfg: Config) -> float:
    """eta_t = eta * min(1, t / warmup) for update t = 1, 2, ..."""
    return cfg.lr * min(1.0, update / cfg.warmup_steps)


def make_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.Adam:
    # lr is set every step by train_step
    return torch.optim.Adam(
        model.parameters(), lr=0.0, betas=cfg.betas, eps=cfg.eps
    )


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    xs: torch.Tensor,
    ys: torch.Tensor,
    lr: float,
) -> torch.Tensor:
    """One optimizer update. Returns the (detached) batch loss."""
    for group in optimizer.param_groups:
        group["lr"] = lr
    loss = F.mse_loss(model(xs, ys), ys)  # mean over B and all k positions
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach()


def atomic_save(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_weights(model: torch.nn.Module, out: Path, step: int) -> None:
    atomic_save(
        cpu_state_dict(model), out / "checkpoints" / f"step-{step:06d}.pt"
    )


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def truncate_loss_log(path: Path, last_step: int) -> None:
    """Drop rows after `last_step` (written after the last latest.pt save)."""
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    kept = [lines[0]] + [
        l for l in lines[1:] if int(l.split(",")[0]) <= last_step
    ]
    path.write_text("\n".join(kept) + "\n")


def saved_step(out: Path) -> int | None:
    """Step of the run's latest.pt, or None if there is none."""
    latest = out / "latest.pt"
    if not latest.exists():
        return None
    return torch.load(latest, map_location="cpu")["step"]


def is_finished(cfg: Config, out: Path) -> bool:
    step = saved_step(out)
    return step is not None and step >= cfg.steps


def train(
    cfg: Config, M: int, out: Path, device: str, bar_position: int = 0
) -> None:
    """Train one run (task diversity M) into `out`.

    Starts fresh if `out` has no latest.pt, resumes if it has one, and does
    nothing if that run is finished. `bar_position` is the progress bar's
    terminal line, so parallel runs don't overwrite each other.
    """
    latest = out / "latest.pt"
    loss_path = out / "loss.csv"
    cfg_path = out / "config.json"

    state: dict[str, Any] | None = None
    if latest.exists():
        if not Config.load_json(cfg_path).same_run_settings(cfg):
            raise SystemExit(f"config differs from {cfg_path}; not resuming")
        # CPU first: load_state_dict moves Adam moments to the params' device
        # but keeps step counters on CPU, as Adam expects.
        state = torch.load(latest, map_location="cpu")
        assert state is not None
        if state["step"] >= cfg.steps:
            tqdm.write(f"M={M}: already finished ({out})")
            return

    tasks = data.make_task_array(cfg)[:M]  # T_M

    model: InContextRegressionTransformer = make_model(cfg)
    model.to(device)
    optimizer = make_optimizer(model, cfg)
    ckpts = set(checkpoint_steps(cfg))

    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start: int = state["step"]
        truncate_loss_log(loss_path, start)
        tqdm.write(f"M={M}: resuming from step {start} ({out})")
    else:
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        dataclasses.replace(cfg, Ms=(M,)).save_json(cfg_path)  # this run only
        loss_path.write_text("step,lr,loss\n")
        start = 0
        save_weights(model, out, 0)
        tqdm.write(f"M={M}: starting ({out})")

    model.train()
    pending: list[tuple[int, float, torch.Tensor]] = []  # flushed in batches

    def flush() -> float | None:
        if not pending:
            return None
        losses = torch.stack([l for _, _, l in pending]).cpu().tolist()
        with loss_path.open("a") as f:
            for (s, lr, _), loss in zip(pending, losses):
                f.write(f"{s},{lr:.8g},{loss:.8g}\n")
        pending.clear()
        return losses[-1]

    bar = tqdm(
        total=cfg.steps,
        initial=start,
        desc=f"M={M}",
        position=bar_position,
        leave=bar_position == 0,
        dynamic_ncols=True,
    )
    last: float | None = None
    for t in range(start + 1, cfg.steps + 1):
        xs, ys = train_batch(tasks, t, cfg)
        lr = lr_at(t, cfg)
        loss = train_step(model, optimizer, xs.to(device), ys.to(device), lr)

        pending.append((t, lr, loss))
        if t % 100 == 0 or t == cfg.steps:
            last = flush()
            bar.set_postfix(loss=f"{last:.4f}", lr=f"{lr:.2e}")
        if t in ckpts:
            save_weights(model, out, t)
        if t % cfg.resume_every == 0 or t == cfg.steps:
            flush()
            atomic_save(
                {
                    "model": cpu_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "step": t,
                },
                latest,
            )
        bar.update(1)
    bar.close()
    tqdm.write(f"M={M}: finished, final loss {last:.4f} ({out})")
