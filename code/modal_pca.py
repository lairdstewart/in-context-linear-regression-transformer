"""
Trajectory PCA of the full-model runs on Modal (spec: docs/pca.typ).

    modal deploy modal_pca.py
    modal run modal_pca.py::start      # predictions, PCA fit, projection
    modal run modal_pca.py::download   # pca.npz, pca_projected.npz, eval.csv

`start` launches an orchestrator on the deployed app and returns. It computes
preds_1.npz (pca.predict_run) for every pre-training and fine-tuning run in
parallel on CPU, fits the joint PCA on the pre-training runs (pca.npz in
full-model/) and projects the fine-tuning runs onto that basis
(pca_projected.npz in full-model-finetune/), all on the Modal Volume
`icl-runs`. `download` copies the results and each run's eval.csv to runs/
(through function return values, because the container's proxy blocks Modal's
blob storage).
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
FIT: str = "all"  # Carroll fits on all of C (App. C.4)
V: int = 4  # Carroll: 2 in the main text, 4 in App. C.3

app = modal.App("icl-pca")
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
def predict_one(root: str, M: int) -> None:
    sys.path.insert(0, REMOTE_CODE)
    from pca import predict_run

    predict_run(Path(RUNS) / root / f"M{M}")
    volume.commit()


@app.function(
    image=image, cpu=8, memory=32768, volumes={RUNS: volume}, timeout=3600
)
def fit_and_project() -> None:
    sys.path.insert(0, REMOTE_CODE)
    from pca import project_sweep, sweep_pca

    volume.reload()
    sweep_pca(Path(RUNS) / PRE, FIT, V)
    project_sweep(Path(RUNS) / PRE, Path(RUNS) / FT)
    volume.commit()


@app.function(image=image, volumes={RUNS: volume}, timeout=6 * 3600)
def run_all() -> None:
    calls = [predict_one.spawn(root, M) for root in (PRE, FT) for M in MS]
    for call in calls:
        call.get()
    fit_and_project.remote()
    print("done")


@app.local_entrypoint()
def start() -> None:
    call = modal.Function.from_name(app.name, "run_all").spawn()
    print(f"started {call.object_id}; follow with `modal app logs {app.name}`")


def result_files() -> list[str]:
    files = [f"{PRE}/pca.npz", f"{FT}/pca_projected.npz"]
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
