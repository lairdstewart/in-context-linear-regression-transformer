"""
Run every M in a config, several at a time.

    uv run python run.py configs/first-test.toml [--workers auto|N] [--device D]

A small model leaves a GPU mostly idle, so throughput goes up by running
several runs in parallel processes. How many is best depends on the hardware,
so `workers=None` ("auto") measures it: a short benchmark of 1, 2, 4, ...
parallel workers on the real config, keeping the fastest total steps/s.

Each worker trains one M at a time with `train.train` and takes the next M
from the queue when done. Crashing or stopping is safe: rerunning resumes.
"""

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from multiprocessing.context import SpawnContext
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

import data
from config import Config
from model import make_model
from train import (
    default_device,
    is_finished,
    make_optimizer,
    train,
    train_step,
)

BENCH_WARMUP_STEPS: int = 20
BENCH_STEPS: int = 150
MIN_GAIN: float = 1.1  # stop adding workers below a 10% throughput gain
MAX_WORKERS: int = 16


def spawn_context() -> SpawnContext:
    # CUDA (and MPS) can't be used in forked children; spawn starts fresh.
    return mp.get_context("spawn")


def threads_per_worker(workers: int) -> int:
    """Split CPU threads (used for data generation) between workers."""
    return max(1, (os.cpu_count() or 1) // workers)


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# --- benchmark ------------------------------------------------------------


def _bench_worker(
    cfg: Config, device: str, threads: int, barrier: Any, results: Any
) -> None:
    """Train on throwaway copies (nothing saved); report steps/s."""
    torch.set_num_threads(threads)
    model = make_model(cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    tasks = data.make_task_array(cfg)[: max(cfg.Ms)]

    def run(first: int, n: int) -> None:
        for t in range(first, first + n):
            xs, ys = data.train_batch(tasks, t, cfg)
            train_step(model, optimizer, xs.to(device), ys.to(device), cfg.lr)
        sync(device)

    run(1, BENCH_WARMUP_STEPS)
    barrier.wait()  # all workers start timing together
    start = time.perf_counter()
    run(1 + BENCH_WARMUP_STEPS, BENCH_STEPS)
    results.put(BENCH_STEPS / (time.perf_counter() - start))


def benchmark(cfg: Config, device: str, workers: int) -> float:
    """Total training steps/s with `workers` runs in parallel."""
    ctx = spawn_context()
    barrier, results = ctx.Barrier(workers), ctx.Queue()
    threads = threads_per_worker(workers)
    procs = [
        ctx.Process(
            target=_bench_worker,
            args=(cfg, device, threads, barrier, results),
        )
        for _ in range(workers)
    ]
    for p in procs:
        p.start()
    rates = [results.get() for _ in procs]
    for p in procs:
        p.join()
    return sum(rates)


def choose_workers(cfg: Config, device: str, max_workers: int) -> int:
    """Double the worker count while total throughput improves by MIN_GAIN."""
    best_n, best_rate = 1, benchmark(cfg, device, 1)
    print(f"benchmark: 1 worker: {best_rate:.1f} steps/s")
    n = 2
    while n <= max_workers:
        rate = benchmark(cfg, device, n)
        print(f"benchmark: {n} workers: {rate:.1f} steps/s")
        if rate < MIN_GAIN * best_rate:
            break
        best_n, best_rate = n, rate
        n *= 2
    print(f"using {best_n} worker(s)")
    return best_n


# --- sweep ----------------------------------------------------------------

_bar_position: int = 0  # per worker process, set by _init_worker


def _init_worker(positions: Any, lock: Any, threads: int) -> None:
    global _bar_position
    _bar_position = positions.get()
    tqdm.set_lock(lock)
    torch.set_num_threads(threads)


def _train_one(cfg: Config, M: int, out: Path, device: str) -> int:
    train(cfg, M, out, device, bar_position=_bar_position)
    return M


def run_sweep(
    cfg: Config, root: Path, device: str, workers: int | None = None
) -> None:
    """Train every M in cfg.Ms into root/M{M}, `workers` at a time
    (None: benchmark to choose)."""
    pending: list[int] = []
    for M in cfg.Ms:
        if is_finished(cfg, root / f"M{M}"):
            print(f"M={M}: already finished ({root / f'M{M}'})")
        else:
            pending.append(M)
    if not pending:
        return

    max_workers = min(len(pending), MAX_WORKERS)
    if workers is None:
        workers = (
            choose_workers(cfg, device, max_workers) if max_workers > 1 else 1
        )
    workers = max(1, min(workers, len(pending)))

    if workers == 1:  # no subprocesses needed
        for M in pending:
            train(cfg, M, root / f"M{M}", device)
        return

    ctx = spawn_context()
    positions = ctx.Queue()
    for i in range(workers):
        positions.put(i)
    failed: dict[int, BaseException] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(positions, ctx.RLock(), threads_per_worker(workers)),
    ) as pool:
        futures: dict[Future[int], int] = {
            pool.submit(_train_one, cfg, M, root / f"M{M}", device): M
            for M in pending
        }
        for fut in as_completed(futures):
            exc = fut.exception()
            if exc is not None:
                failed[futures[fut]] = exc
                tqdm.write(f"M={futures[fut]}: FAILED: {exc!r}")
    if failed:
        raise SystemExit(f"failed runs: M = {sorted(failed)}; rerun to retry")


def main() -> None:
    p = argparse.ArgumentParser(description="Train one run per M in a config.")
    p.add_argument("config", type=Path, help="TOML file, e.g. configs/x.toml")
    p.add_argument("--device", default=default_device())  # cuda, mps, cpu
    p.add_argument(
        "--workers",
        default="auto",
        help="parallel runs: a number, or 'auto' to benchmark and pick",
    )
    args = p.parse_args()

    workers: int | None = None if args.workers == "auto" else int(args.workers)
    cfg = Config.from_toml(args.config)
    root = Path(__file__).parent / "runs" / args.config.stem
    run_sweep(cfg, root, args.device, workers)


if __name__ == "__main__":
    main()
