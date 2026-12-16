"""Estimate the local learning coefficient (LLC) of a checkpoint
(spec: docs/evaluation.typ).

Usage: uv run python llc.py runs/<name>/M64   (one run)
       uv run python llc.py runs/<name>       (every M*/ in a sweep)
       [--step N] (default: the final checkpoint)  [--device D]

Carroll et al. 2025, App. F: C SGLD chains started at w*, sampling

    p(w) ~ exp(-nbeta * l_n(w) - gamma/2 * |w - w*|^2),

and llc = nbeta * (mean SGLD batch loss over chains and draws - l_n(w*)).
Where Carroll is silent we follow Hoogland et al.'s code (timaeus-research/icl
@ 5baf730, src/icl/analysis/sample.py): every SGLD batch is fresh from q_M, and
l_n(w*) is the mean loss on a fixed set of eval_size sequences from q_M.

Writes <run>/llc/step-XXXXXX.npz: traces (chains, burnin + draws; the SGLD
batch loss at every step), init_loss, llc, llc_chains (per-chain estimates)
and config (LLCConfig as JSON). Existing files are skipped.
"""

import argparse
import copy
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import data
from config import Config
from eval import ckpt_step, run_dirs
from model import make_model
from rng import derive_seed, make_generator
from sgld import SGLD
from train import default_device


@dataclass(frozen=True)
class LLCConfig:
    """Defaults: Carroll App. F.3, Table 2 (and Hoogland for eval_size)."""

    num_chains: int = 8  # C
    burnin: int = 2500  # steps per chain before the draws
    draws: int = 1500  # one draw per step after burn-in
    nbeta: float = 30.0  # n * beta
    epsilon: float = 5e-5  # SGLD step size
    gamma: float = 0.01  # localization strength
    batch_size: int = 1024  # m, sequences per SGLD batch
    eval_size: int = 2**17  # sequences used for l_n(w*)
    eval_batch_size: int = 8192  # memory only; doesn't change l_n(w*)
    seed: int = 5  # SGLD batches, SGLD noise and the l_n(w*) set
    tf32: bool = True  # TF32 matmuls on CUDA during SGLD (1.4x faster)


BatchLoss = Callable[[], torch.Tensor]


def sample_chain(
    model: torch.nn.Module,
    batch_loss: BatchLoss,
    lcfg: LLCConfig,
    noise_gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Run one SGLD chain from the current weights of `model` (w*), which are
    restored at the end. `batch_loss()` draws a new batch and returns the mean
    loss of `model` on it (it may call a compiled wrapper of `model`).

    Returns the batch loss at every step, shape (burnin + draws,), before that
    step's update (as Hoogland's sample_single_chain records it).
    """
    w_star = copy.deepcopy(model.state_dict())
    model.train()
    optimizer = SGLD(
        model.parameters(),
        lr=lcfg.epsilon,
        nbeta=lcfg.nbeta,
        elasticity=lcfg.gamma,
        generator=noise_gen,
    )
    n = lcfg.burnin + lcfg.draws
    device = next(model.parameters()).device
    losses = torch.empty(n, device=device)
    for i in range(n):
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss()
        loss.backward()
        optimizer.step()
        losses[i] = loss.detach()
    model.load_state_dict(w_star)
    return losses.cpu()


@torch.no_grad()
def dataset_loss(
    model: torch.nn.Module,
    xs: torch.Tensor,
    ys: torch.Tensor,
    batch_size: int,
    device: str,
) -> float:
    """MSE (mean over sequences and all k positions) of `model` on (xs, ys)."""
    model.eval()
    total = 0.0
    for i in range(0, len(xs), batch_size):
        bx, by = xs[i : i + batch_size].to(device), ys[i : i + batch_size]
        total += F.mse_loss(model(bx, by.to(device)), by.to(device)).item() * (
            len(bx)
        )
    return total / len(xs)


def init_loss(
    model: torch.nn.Module,
    tasks: torch.Tensor,
    cfg: Config,
    lcfg: LLCConfig,
    device: str,
) -> float:
    """l_n(w*): mean MSE of `model` on a fixed set of lcfg.eval_size
    sequences from q_M (always in full fp32)."""
    eval_gen = make_generator(lcfg.seed, 0)
    xs, ys, _ = data.sample_batch(
        tasks, lcfg.eval_size, eval_gen, cfg.k, cfg.d, cfg.sigma2
    )
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return dataset_loss(model, xs, ys, lcfg.eval_batch_size, device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def sample_traces(
    model: torch.nn.Module,
    tasks: torch.Tensor,
    cfg: Config,
    lcfgs: list[LLCConfig],
    device: str,
    compile: bool = False,
    verbose: bool = False,
) -> list[np.ndarray]:
    """One SGLD chain per entry of `lcfgs` from w* (`model`, on `device`, not
    changed) on data q_M (task set `tasks`). Chain c uses lcfgs[c]'s sampler
    settings and its seed mixed with (1, c) for batches and (2, c) for noise.
    compile: torch.compile the model (same results, about 1.3x faster on CUDA).

    Returns each chain's batch loss at every step.
    """
    work = copy.deepcopy(model)
    fwd = torch.compile(work) if compile else work
    traces = []
    for c, lcfg in enumerate(tqdm(lcfgs, desc="chains", disable=not verbose)):
        batch_gen = make_generator(lcfg.seed, 1, c)
        noise_gen = torch.Generator(device=device).manual_seed(
            derive_seed(lcfg.seed, 2, c)
        )

        def batch_loss() -> torch.Tensor:
            bx, by, _ = data.sample_batch(
                tasks, lcfg.batch_size, batch_gen, cfg.k, cfg.d, cfg.sigma2
            )
            bx, by = bx.to(device), by.to(device)
            return F.mse_loss(fwd(bx, by), by)

        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = lcfg.tf32
        try:
            tr = sample_chain(work, batch_loss, lcfg, noise_gen)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        traces.append(tr.double().numpy())
    return traces


def estimate_llc(
    model: torch.nn.Module,
    tasks: torch.Tensor,
    cfg: Config,
    lcfg: LLCConfig,
    device: str,
    compile: bool = False,
    verbose: bool = False,
) -> dict[str, object]:
    """LLC of `model` (w*, on `device`) for data q_M with task set `tasks`.

    Returns init_loss, traces (chains, steps), llc, llc_chains.
    """
    loss0 = init_loss(model, tasks, cfg, lcfg, device)
    lcfgs = [lcfg] * lcfg.num_chains
    tr = np.stack(
        sample_traces(model, tasks, cfg, lcfgs, device, compile, verbose)
    )
    draws = tr[:, lcfg.burnin :]
    llc_chains = lcfg.nbeta * (draws.mean(axis=1) - loss0)
    return {
        "init_loss": loss0,
        "traces": tr,
        "llc": float(lcfg.nbeta * (draws.mean() - loss0)),
        "llc_chains": llc_chains,
    }


def llc_path(run: Path, step: int) -> Path:
    return run / "llc" / f"step-{step:06d}.npz"


def llc_run(run: Path, step: int | None, lcfg: LLCConfig, device: str) -> None:
    """Estimate the LLC of one checkpoint of `run` (None: the last one)."""
    cfg = Config.load_json(run / "config.json")
    M = cfg.Ms[0]
    if step is None:
        step = max(ckpt_step(p) for p in (run / "checkpoints").glob("*.pt"))
    out = llc_path(run, step)
    if out.exists():
        print(f"M={M}: step {step} already done ({out})")
        return
    model = make_model(cfg).to(device)
    ckpt = run / "checkpoints" / f"step-{step:06d}.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    tasks = data.training_tasks(cfg, M)
    res = estimate_llc(
        model, tasks, cfg, lcfg, device, device.startswith("cuda"), True
    )
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **res, config=json.dumps(asdict(lcfg)))  # type: ignore[arg-type]
    chains = np.asarray(res["llc_chains"])
    print(
        f"M={M}, step {step}: llc {res['llc']:.2f} "
        f"(chain std {chains.std(ddof=1):.2f}), "
        f"init loss {res['init_loss']:.4g} ({out})"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Estimate the LLC.")
    p.add_argument(
        "dir", type=Path, help="a run (runs/x/M64) or sweep (runs/x)"
    )
    p.add_argument("--step", type=int, default=None, help="default: last")
    p.add_argument("--device", default=default_device())
    args = p.parse_args()
    for run in run_dirs(args.dir):
        llc_run(run, args.step, LLCConfig(), args.device)


if __name__ == "__main__":
    main()
