"""
Distance to ridge and dMMSE over training on Modal (spec: docs/pca.typ).

    modal deploy modal_distance.py
    modal run modal_distance.py::start      # predictions on D_new(1), distances
    modal run modal_distance.py::download   # distance.npz, eval.csv
    modal run modal_distance.py::start_all_tasks     # on D(M), D_new(M)
    modal run modal_distance.py::download_all_tasks  # distance_M.npz
    modal run modal_distance.py::start_all_tasks --probe inf     # on D(inf)
    modal run modal_distance.py::download_all_tasks --probe inf  # distance_inf.npz

`start` launches an orchestrator on the deployed app and returns. It computes
each fine-tuning run's preds_1new.npz in parallel on CPU, then runs
distance.py on the Modal Volume `icl-runs` (pre-training reuses preds_1.npz
from modal_pca.py). `download` copies the results to runs/ one file per call
(the container's proxy blocks Modal's blob storage).
"""

import sys
from pathlib import Path

import modal

CODE: Path = Path(__file__).parent
REMOTE_CODE: str = "/root/code"
RUNS: str = "/runs"
PRE: str = "full-model"
FT: str = "full-model-finetune"
MS: list[int] = [16, 24, 32, 46, 64, 90]

app = modal.App("icl-distance")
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


@app.function(
    image=image, cpu=8, memory=8192, volumes={RUNS: volume}, timeout=4 * 3600
)
def predict_one(M: int) -> None:
    sys.path.insert(0, REMOTE_CODE)
    from distance import NEW_PREDS, d1_new_inputs
    from config import Config
    from pca import predict_run

    run = Path(RUNS) / FT / f"M{M}"
    inputs = d1_new_inputs(Config.load_json(run / "config.json"))
    predict_run(run, inputs, NEW_PREDS)
    volume.commit()


@app.function(
    image=image, cpu=8, memory=16384, volumes={RUNS: volume}, timeout=3600
)
def distances() -> None:
    sys.path.insert(0, REMOTE_CODE)
    from distance import ft_distances, pre_distances

    volume.reload()
    print(pre_distances(Path(RUNS) / PRE))
    print(ft_distances(Path(RUNS) / PRE, Path(RUNS) / FT))
    volume.commit()


@app.function(image=image, volumes={RUNS: volume}, timeout=6 * 3600)
def run_all() -> None:
    for call in [predict_one.spawn(M) for M in MS]:
        call.get()
    distances.remote()
    print("done")


@app.function(
    image=image, cpu=8, memory=8192, volumes={RUNS: volume}, timeout=6 * 3600
)
def predict_all_tasks_one(root: str, M: int, probe: str) -> None:
    sys.path.insert(0, REMOTE_CODE)
    from config import Config
    from distance import dm_inputs, preds_name
    from pca import predict_run

    run = Path(RUNS) / root / f"M{M}"
    new = root == FT
    cfg = Config.load_json(run / "config.json")
    xs, ys, _ = dm_inputs(cfg, M, new, probe)
    predict_run(run, (xs, ys), preds_name(new, probe))
    volume.commit()


@app.function(
    image=image, cpu=8, memory=16384, volumes={RUNS: volume}, timeout=3600
)
def all_task_distances(probe: str) -> None:
    sys.path.insert(0, REMOTE_CODE)
    from distance import all_task_distances

    volume.reload()
    print(all_task_distances(Path(RUNS) / PRE, False, probe))
    print(all_task_distances(Path(RUNS) / FT, True, probe))
    volume.commit()


@app.function(image=image, volumes={RUNS: volume}, timeout=8 * 3600)
def run_all_tasks(probe: str) -> None:
    calls = [
        predict_all_tasks_one.spawn(root, M, probe)
        for root in (PRE, FT)
        for M in MS
    ]
    for call in calls:
        call.get()
    all_task_distances.remote(probe)
    print("done")


@app.local_entrypoint()
def start_all_tasks(probe: str = "M") -> None:
    call = modal.Function.from_name(app.name, "run_all_tasks").spawn(probe)
    print(f"started {call.object_id}; follow with `modal app logs {app.name}`")


@app.local_entrypoint()
def download_all_tasks(probe: str = "M") -> None:
    for name in (f"{PRE}/distance_{probe}.npz", f"{FT}/distance_{probe}.npz"):
        dest = CODE / "runs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(read_file.remote(name))
        print(dest)


@app.local_entrypoint()
def start() -> None:
    call = modal.Function.from_name(app.name, "run_all").spawn()
    print(f"started {call.object_id}; follow with `modal app logs {app.name}`")


def result_files() -> list[str]:
    files = [f"{PRE}/distance.npz", f"{FT}/distance.npz"]
    for root in (PRE, FT):
        files += [
            f"{root}/M{M}/{n}" for M in MS for n in ("config.json", "eval.csv")
        ]
    return files


@app.function(image=image, volumes={RUNS: volume})
def read_file(name: str) -> bytes:
    """One file per call: a larger return would go through Modal's blob
    storage."""
    return (Path(RUNS) / name).read_bytes()


@app.local_entrypoint()
def download() -> None:
    for name in result_files():
        dest = CODE / "runs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(read_file.remote(name))
        print(dest)
