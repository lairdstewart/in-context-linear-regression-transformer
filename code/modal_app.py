"""
Train and evaluate a config on Modal: one GPU per M, then eval.py per M on CPU.

    modal deploy modal_app.py
    modal run modal_app.py::sweep --config configs/full-model.toml
    modal run modal_app.py::download --config configs/full-model.toml

Runs live on the Modal Volume `icl-runs` at <config name>/M{M}/, laid out as
in train.py. `sweep` starts run_sweep on the deployed app and returns, so the
sweep doesn't depend on the local client (a `modal run --detach` sweep
stopped after training, before eval). Rerunning it skips finished training and
evaluates only missing checkpoints.
A preempted training run is retried and resumes from its latest.pt.
`download` copies config.json and eval.csv of every run to
runs/<config name>/.
"""

import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import modal

if TYPE_CHECKING:
    from config import Config

GPU: str = "L40S"
COMMIT_EVERY_S: float = 300.0  # persist checkpoints in case of preemption
CODE: Path = Path(__file__).parent
REMOTE_CODE: str = "/root/code"
RUNS: str = "/runs"

app = modal.App("icl-train")
volume = modal.Volume.from_name("icl-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.15.0", "numpy", "tqdm", "matplotlib")
    .add_local_dir(
        CODE,
        REMOTE_CODE,
        ignore=["runs", ".venv", "**/__pycache__", "tests"],
    )
)


def _config(config: str) -> "tuple[Config, Path]":
    """The Config in REMOTE_CODE/config and the run root on the Volume."""
    sys.path.insert(0, REMOTE_CODE)
    from config import Config

    cfg = Config.from_toml(Path(REMOTE_CODE) / config)
    return cfg, Path(RUNS) / Path(config).stem


def _commit_periodically(stop: threading.Event) -> None:
    while not stop.wait(COMMIT_EVERY_S):
        volume.commit()


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=16384,
    volumes={RUNS: volume},
    timeout=4 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=10.0),
)
def train_one(config: str, M: int) -> None:
    cfg, root = _config(config)
    from train import train

    stop = threading.Event()
    committer = threading.Thread(target=_commit_periodically, args=(stop,))
    committer.start()
    try:
        train(cfg, M, root / f"M{M}", "cuda")
    finally:
        stop.set()
        committer.join()
        volume.commit()


@app.function(
    image=image,
    cpu=8,
    memory=8192,
    volumes={RUNS: volume},
    timeout=4 * 3600,
    retries=2,
)
def eval_one(config: str, M: int) -> None:
    _, root = _config(config)
    from eval import eval_run

    eval_run(root / f"M{M}")
    volume.commit()


@app.function(image=image, volumes={RUNS: volume}, timeout=12 * 3600)
def run_sweep(config: str) -> None:
    """Train every M in parallel, then evaluate each as it finishes."""
    cfg, _ = _config(config)
    trains = {M: train_one.spawn(config, M) for M in cfg.Ms}
    evals = []
    for M, call in trains.items():
        call.get()
        print(f"M={M}: trained; evaluating")
        evals.append(eval_one.spawn(config, M))
    for call in evals:
        call.get()
    print("done")


@app.local_entrypoint()
def sweep(config: str) -> None:
    call = modal.Function.from_name(app.name, "run_sweep").spawn(config)
    print(f"started {call.object_id}; follow with `modal app logs {app.name}`")


@app.function(image=image, volumes={RUNS: volume})
def read_results(config: str, M: int) -> dict[str, bytes]:
    """config.json and eval.csv of one run (small enough to return directly;
    the container's proxy blocks Modal's blob storage)."""
    run = Path(RUNS) / Path(config).stem / f"M{M}"
    return {
        name: (run / name).read_bytes()
        for name in ("config.json", "eval.csv")
        if (run / name).exists()
    }


@app.local_entrypoint()
def download(config: str) -> None:
    from config import Config

    local = CODE / "runs" / Path(config).stem
    for M in Config.from_toml(CODE / config).Ms:
        for name, content in read_results.remote(config, M).items():
            dest = local / f"M{M}" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            print(dest)
