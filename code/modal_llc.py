"""
LLC estimates for the full-model runs on Modal (spec: docs/evaluation.typ).

    modal deploy modal_llc.py
    modal run modal_llc.py::calibrate             # SGLD grid sweep on pilots
    modal run modal_llc.py::over_time --m 24      # LLC over pre-training
    modal run modal_llc.py::over_time --m 24 --root full-model-finetune --last 70000
    modal run modal_llc.py::download --what calibration   (or --what M24,
                                         or --what full-model-finetune/M24)

Checkpoints are read from the Modal Volume `icl-runs` (<root>/M{M}/, root
full-model for pre-training, full-model-finetune for fine-tuning). Each
job runs on one GPU and at most MAX_GPUS run at once. `calibrate` and
`over_time` start an orchestrator on the deployed app and return, so the work
doesn't depend on the local client. Results are written to the Volume:
calibration traces to llc-calibration/, LLC estimates to <root>/M{M}/llc/
(as llc.py writes them; existing ones are skipped). `download` copies them
to runs/ (through function return values, because the container's proxy
blocks Modal's blob storage).
"""

import json
import sys
from pathlib import Path
from typing import Any

import modal

GPU: str = "L40S"
MAX_GPUS: int = 4  # GPUs this app uses at once
CODE: Path = Path(__file__).parent
REMOTE_CODE: str = "/root/code"
RUNS: str = "/runs"
RUN_ROOT: str = "full-model"  # configs/full-model.toml
CAL_DIR: str = "llc-calibration"

# Calibration grid (Carroll App. F.3): epsilon in [1e-6, 1e-3] and
# nbeta in {10, 30, 100, 300, 1000}, with 500 burn-in + 1000 draws.
CAL_EPSILONS: list[float] = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
CAL_NBETAS: list[float] = [10.0, 30.0, 100.0, 300.0, 1000.0]
CAL_CHAINS: int = 2  # chains per grid point
CAL_BURNIN: int = 500
CAL_DRAWS: int = 1000
# Pilot checkpoints: the smallest and largest M, each early (step 500, before
# the D(inf) minimum), around t_crit (5k) and at the end (150k).
CAL_PILOTS: list[tuple[int, int]] = [
    (M, t) for M in (16, 90) for t in (500, 5000, 150000)
]
NUM_OVER_TIME: int = 20  # log-spaced checkpoints from step 100 to `last`

app = modal.App("icl-llc")
volume = modal.Volume.from_name("icl-runs")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.15.0", "numpy", "tqdm", "matplotlib")
    .add_local_dir(
        CODE,
        REMOTE_CODE,
        ignore=["runs", ".venv", "**/__pycache__", "tests"],
    )
)


def _run(M: int, root: str = RUN_ROOT) -> Path:
    sys.path.insert(0, REMOTE_CODE)
    return Path(RUNS) / root / f"M{M}"


def _load(M: int, step: int, root: str = RUN_ROOT) -> tuple[Any, Any, Any]:
    """(cfg, model on cuda, tasks) for checkpoint `step` of run M. For a
    fine-tuning run, tasks are its new tasks (data.training_tasks)."""
    run = _run(M, root)
    import torch

    import data
    from config import Config
    from model import make_model

    cfg = Config.load_json(run / "config.json")
    model = make_model(cfg).to("cuda")
    ckpt = run / "checkpoints" / f"step-{step:06d}.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    return cfg, model, data.training_tasks(cfg, M)


def nearest_ckpts(run: Path, targets: list[int]) -> list[int]:
    """The saved checkpoint step nearest (in log step) to each target."""
    import math

    from eval import ckpt_step

    steps = [ckpt_step(p) for p in (run / "checkpoints").glob("*.pt")]
    steps = [s for s in steps if s > 0]
    return [
        min(steps, key=lambda s: abs(math.log(s) - math.log(t)))
        for t in targets
    ]


def cal_path(M: int, step: int, nbeta: float) -> Path:
    return Path(RUNS) / CAL_DIR / f"M{M}-step-{step:06d}-nbeta-{nbeta:g}.npz"


@app.function(
    image=image,
    gpu=GPU,
    volumes={RUNS: volume},
    timeout=3 * 3600,
    max_containers=MAX_GPUS,
    retries=2,
)
def calibrate_one(M: int, step: int, nbeta: float) -> None:
    """CAL_CHAINS chains per epsilon of the grid at one nbeta, on one
    checkpoint. Writes traces (eps, chains, steps), epsilons, nbeta,
    init_loss, M, step, burnin."""
    import dataclasses

    import numpy as np

    out = cal_path(M, step, nbeta)
    if out.exists():
        return
    cfg, model, tasks = _load(M, step)
    from llc import LLCConfig, init_loss, sample_traces

    base = LLCConfig(burnin=CAL_BURNIN, draws=CAL_DRAWS, nbeta=nbeta)
    lcfgs = [
        dataclasses.replace(base, epsilon=e)
        for e in CAL_EPSILONS
        for _ in range(CAL_CHAINS)
    ]
    tr = np.stack(sample_traces(model, tasks, cfg, lcfgs, "cuda", True))
    out.parent.mkdir(exist_ok=True)
    np.savez(
        out,
        traces=tr.reshape(len(CAL_EPSILONS), CAL_CHAINS, -1),
        epsilons=np.array(CAL_EPSILONS),
        nbeta=nbeta,
        init_loss=init_loss(model, tasks, cfg, base, "cuda"),
        M=M,
        step=step,
        burnin=CAL_BURNIN,
    )
    volume.commit()
    print(f"M={M} step {step} nbeta {nbeta:g}: done")


@app.function(image=image, volumes={RUNS: volume}, timeout=12 * 3600)
def run_calibration() -> None:
    jobs = []
    for M, t in CAL_PILOTS:
        step = nearest_ckpts(_run(M), [t])[0]
        jobs += [(M, step, nb) for nb in CAL_NBETAS]
    list(calibrate_one.starmap(jobs))
    print("done")


@app.function(
    image=image,
    gpu=GPU,
    volumes={RUNS: volume},
    timeout=3 * 3600,
    max_containers=MAX_GPUS,
    retries=2,
)
def llc_one(M: int, step: int, root: str = RUN_ROOT) -> None:
    """LLC of one checkpoint with the LLCConfig defaults (as llc.llc_run)."""
    from dataclasses import asdict

    import numpy as np

    run = _run(M, root)
    from llc import LLCConfig, estimate_llc, llc_path

    out = llc_path(run, step)
    if out.exists():
        return
    cfg, model, tasks = _load(M, step, root)
    lcfg = LLCConfig()
    res = estimate_llc(model, tasks, cfg, lcfg, "cuda", compile=True)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **res, config=json.dumps(asdict(lcfg)))  # type: ignore[arg-type]
    volume.commit()
    print(f"{root} M={M} step {step}: llc {res['llc']:.2f}")


@app.function(image=image, volumes={RUNS: volume}, timeout=12 * 3600)
def run_over_time(
    M: int, root: str = RUN_ROOT, last: int = 150000, num: int = NUM_OVER_TIME
) -> None:
    """LLC at the checkpoints nearest `num` log-spaced steps from 100 to
    `last` (the run's final step)."""
    import numpy as np

    targets = np.geomspace(100, last, num).round().astype(int)
    steps = sorted(set(nearest_ckpts(_run(M, root), targets.tolist())))
    list(llc_one.starmap([(M, s, root) for s in steps]))
    print("done")


@app.function(image=image, volumes={RUNS: volume})
def list_results(what: str) -> list[str]:
    """Paths (relative to the Volume) of the results of `what`:
    "calibration", "M{M}" or "<root>/M{M}"."""
    root = Path(RUNS)
    if what == "calibration":
        d = root / CAL_DIR
    else:
        run_root, _, m = what.rpartition("/")
        d = _run(int(m[1:]), run_root or RUN_ROOT) / "llc"
    return sorted(str(p.relative_to(root)) for p in d.glob("*.npz"))


@app.function(image=image, volumes={RUNS: volume})
def read_file(path: str) -> bytes:
    return (Path(RUNS) / path).read_bytes()


def _spawn(name: str, *args: Any) -> None:
    call = modal.Function.from_name(app.name, name).spawn(*args)
    print(f"started {call.object_id}; follow with `modal app logs {app.name}`")


@app.local_entrypoint()
def calibrate() -> None:
    _spawn("run_calibration")


@app.local_entrypoint()
def over_time(
    m: int, root: str = RUN_ROOT, last: int = 150000, num: int = NUM_OVER_TIME
) -> None:
    _spawn("run_over_time", m, root, last, num)


@app.local_entrypoint()
def download(what: str) -> None:
    paths = list_results.remote(what)
    for path, content in zip(paths, read_file.map(paths)):
        dest = CODE / "runs" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        print(dest)
