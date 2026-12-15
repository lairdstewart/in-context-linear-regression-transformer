"""
Train the in-context regression model on q_M(S), one run per M in a config
(spec: docs/main.typ).

`train` trains one run; run.py runs all Ms of a config. Rerunning resumes
unfinished runs and skips finished ones. It refuses to resume a run whose
config has changed.

A fine-tuning config (cfg.finetune_from set) starts from the final weights of
runs/<finetune_from>/M{M} instead of a fresh init and trains on M new tasks,
with a fresh optimizer and the same LR schedule. With cfg.plateau_window set,
a run stops once its losses plateau (see Config).

Outputs in runs/<config name>/M{M}/:
    config.json                 the Config of this run (Ms = just this M)
    checkpoints/step-XXXXXX.pt  model state_dict after XXXXXX updates
    latest.pt                   model + optimizer + step (+ done), for resuming
    loss.csv                    step, lr, training loss (every update)
    loss_inf.csv                step, D(inf) loss (every 100 updates; only
                                with plateau stopping)
"""

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

import data
from config import Config
from model import InContextRegressionTransformer, make_model


def log_checkpoint_steps(cfg: Config) -> list[int]:
    """floor(T^(j/(N-1))) for j = 0..N-1, N = cfg.num_log_ckpts (Carroll
    A.4). Duplicates early on are merged, so there are fewer than N."""
    T, N = cfg.steps, cfg.num_log_ckpts
    return sorted({math.floor(T ** (j / (N - 1))) for j in range(N)})


def checkpoint_steps(cfg: Config) -> list[int]:
    """Log-spaced steps, every cfg.linear_ckpt_every steps up to
    cfg.last_step, and 0 and T."""
    lin_steps = set(range(0, cfg.last_step + 1, cfg.linear_ckpt_every))
    return sorted(set(log_checkpoint_steps(cfg)) | lin_steps | {0, cfg.steps})


def calc_lr(update: int, cfg: Config) -> float:
    """eta_t = eta * min(1, (t - 1) / (warmup - 1)) for update t = 1, 2, ...

    Linear from 0 at update 1 to eta at update `warmup`, then constant
    (Carroll A.3). Update t uses the LR after t - 1 scheduler steps, as with
    PyTorch's schedulers in Hoogland et al.'s code.
    """
    return cfg.lr * min(1.0, (update - 1) / (cfg.warmup_steps - 1))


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


INF_EVERY: int = 100  # D(inf) loss logging interval for plateau stopping


def window_means(path: Path, col: int, t: int, w: int) -> tuple[float, float]:
    """Mean of column `col` of a step-indexed CSV over steps (t-2w, t-w] and
    (t-w, t]."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    step, y = a[:, 0], a[:, col]
    prev = y[(step > t - 2 * w) & (step <= t - w)].mean()
    last = y[(step > t - w) & (step <= t)].mean()
    return float(prev), float(last)


def plateaued(cfg: Config, out: Path, t: int) -> bool:
    """Plateau stopping rule (see Config) at step t."""
    w = cfg.plateau_window
    if t % w or t < cfg.warmup_steps + 2 * w:
        return False
    for name, col in (("loss.csv", 2), ("loss_inf.csv", 1)):
        prev, last = window_means(out / name, col, t, w)
        if abs(last - prev) > cfg.plateau_tol * prev:
            return False
    return True


def pretrained_weights(cfg: Config, M: int, out: Path) -> Path:
    """Final checkpoint of the run a fine-tuning run starts from: the same M
    in the sibling sweep runs/<cfg.finetune_from>."""
    src = out.parent.parent / cfg.finetune_from / f"M{M}"
    src_cfg = Config.load_json(src / "config.json")
    return src / "checkpoints" / f"step-{src_cfg.last_step:06d}.pt"


def truncate_loss_log(path: Path, last_step: int) -> None:
    """Drop rows after `last_step` (written after the last latest.pt save)."""
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    kept = [lines[0]] + [
        l for l in lines[1:] if int(l.split(",")[0]) <= last_step
    ]
    path.write_text("\n".join(kept) + "\n")


def load_latest(out: Path) -> dict[str, Any] | None:
    latest = out / "latest.pt"
    if not latest.exists():
        return None
    return torch.load(latest, map_location="cpu")


def state_finished(cfg: Config, state: dict[str, Any] | None) -> bool:
    if state is None:
        return False
    return state.get("done", False) or state["step"] >= cfg.last_step


def is_finished(cfg: Config, out: Path) -> bool:
    return state_finished(cfg, load_latest(out))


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
    inf_path = out / "loss_inf.csv"
    cfg_path = out / "config.json"

    # CPU first: load_state_dict moves Adam moments to the params' device
    # but keeps step counters on CPU, as Adam expects.
    state = load_latest(out)
    if state is not None:
        if not Config.load_json(cfg_path).same_run_settings(cfg):
            raise SystemExit(f"config differs from {cfg_path}; not resuming")
        if state_finished(cfg, state):
            tqdm.write(f"M={M}: already finished ({out})")
            return

    tasks = data.training_tasks(cfg, M)
    log_inf = cfg.plateau_window > 0
    if log_inf:
        inf_xs, inf_ys = data.make_eval_sets(cfg, M)["inf"]
        inf_xs, inf_ys = inf_xs.to(device), inf_ys.to(device)

    model: InContextRegressionTransformer = make_model(cfg)
    model.to(device)
    optimizer = make_optimizer(model, cfg)
    ckpts = set(checkpoint_steps(cfg))

    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start: int = state["step"]
        truncate_loss_log(loss_path, start)
        if log_inf:
            truncate_loss_log(inf_path, start)
        tqdm.write(f"M={M}: resuming from step {start} ({out})")
    else:
        if cfg.finetune_from:
            init = pretrained_weights(cfg, M, out)
            model.load_state_dict(torch.load(init, map_location="cpu"))
            tqdm.write(f"M={M}: fine-tuning from {init}")
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        dataclasses.replace(cfg, Ms=(M,)).save_json(cfg_path)  # this run only
        loss_path.write_text("step,lr,loss\n")
        if log_inf:
            inf_path.write_text("step,loss_inf\n")
        start = 0
        save_weights(model, out, 0)
        tqdm.write(f"M={M}: starting ({out})")

    model.train()
    # list[(step, learning rate, loss)] that haven't been written to out yet.
    # Flushed in batches
    pending: list[tuple[int, float, torch.Tensor]] = []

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
        total=cfg.last_step,
        initial=start,
        desc=f"M={M}",
        position=bar_position,
        leave=bar_position == 0,
        dynamic_ncols=True,
    )
    last: float | None = None
    for t in range(start + 1, cfg.last_step + 1):
        xs, ys = data.train_batch(tasks, t, cfg)
        lr = calc_lr(t, cfg)
        loss = train_step(model, optimizer, xs.to(device), ys.to(device), lr)

        pending.append((t, lr, loss))
        if t % 100 == 0 or t == cfg.last_step:
            last = flush()
            bar.set_postfix(loss=f"{last:.4f}", lr=f"{lr:.2e}")
        if log_inf and t % INF_EVERY == 0:
            with torch.no_grad():
                loss_inf = F.mse_loss(model(inf_xs, inf_ys), inf_ys).item()
            with inf_path.open("a") as f:
                f.write(f"{t},{loss_inf:.8g}\n")
        if t in ckpts:
            save_weights(model, out, t)
        if t % cfg.resume_every == 0 or t == cfg.last_step:
            flush()
            done = t == cfg.last_step or (log_inf and plateaued(cfg, out, t))
            if done and t not in ckpts:
                save_weights(model, out, t)
            atomic_save(
                {
                    "model": cpu_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "step": t,
                    "done": done,
                },
                latest,
            )
            if done:
                break
        bar.update(1)
    bar.close()
    tqdm.write(f"M={M}: finished at step {t}, final loss {last:.4f} ({out})")
