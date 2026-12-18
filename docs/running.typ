#import "defs.typ": *

= Running

All commands run from `code/`.

== Setup

On a new machine: `uv sync`, then `uv run pytest`.

== Training

Write a TOML file in `configs/` to set the values of `Config` in `config.py`.

```sh
uv run pytest                                               # tests, ~10 s
uv run python run.py configs/smoke.toml                     # 2k steps, ~2 min
caffeinate -i uv run python run.py configs/first-test.toml  # the real run
```

All $M$s in a config run in a queue, several at a time. `--workers auto` (the
default) first benchmarks 1, 2, 4, ... parallel runs for \~1 min and picks the
fastest; `--workers N` skips that.

The device is picked automatically (CUDA, then MPS, then CPU); override with
`--device`.

If a run is interrupted, rerunning restarts from the last 1k-step save, so up to
999 updates are redone (same data; a resumed smoke run matched an uninterrupted
one bit for bit on MPS, though MPS doesn't guarantee that).

Plot a run's training loss (raw and smoothed, log scale; works mid-run):

```sh
uv run python plot_loss.py runs/first-test/M64/loss.csv
```

== On Modal

One L40S per $M$, then `eval.py` per $M$ on CPU; runs live on the Modal Volume
`icl-runs`. Needs `pip install 'modal[api-proxy-support]'` behind a proxy.

```sh
modal deploy modal_app.py      # after every code change
modal run modal_app.py::sweep --config configs/full-model.toml
modal run modal_app.py::download --config configs/full-model.toml  # eval.csv
```

Fine-tuning reads the `full-model` checkpoints from the Volume, so it runs the
same way with `--config configs/full-model-finetune.toml`. Locally, `run.py`
looks for them in `runs/full-model/`.

`download` copies each run's `config.json` and `eval.csv` to `runs/<name>/`;
checkpoints stay on the Volume.

== Evaluation

Safe to run during training.

```sh
uv run python eval.py runs/first-test/M64          # one run
uv run python eval.py runs/first-test              # every M*/ in a sweep
uv run python plot_eval.py runs/first-test/M64
uv run python plot_eval_sweep.py runs/first-test   # D(inf) for every M [out.png]
uv run python plot_finetune.py runs/full-model runs/full-model-finetune  # [prefix]
```

== Trajectory PCA

Safe to run during training.

```sh
uv run python pca.py runs/first-test            # [--fit all|log] [--v 4]
uv run python plot_pca.py runs/first-test       # [out.png]
```

Fine-tuning runs are projected onto the pre-training basis, not refit:

```sh
uv run python pca.py runs/full-model --project runs/full-model-finetune
uv run python plot_pca_finetune.py runs/full-model runs/full-model-finetune  # [prefix]
```

On Modal, for `configs/full-model.toml` and its fine-tuning runs (CPU only):

```sh
modal deploy modal_pca.py
modal run modal_pca.py::start      # predictions, fit, projection
modal run modal_pca.py::download   # pca.npz, pca_projected.npz, eval.csv
```

Distance to ridge and dMMSE (@distance), after `pca.py` has written
`preds_1.npz`:

```sh
uv run python distance.py runs/full-model runs/full-model-finetune
uv run python plot_distance.py runs/full-model runs/full-model-finetune  # [prefix]
modal deploy modal_distance.py     # or on Modal (CPU only):
modal run modal_distance.py::start
modal run modal_distance.py::download   # distance.npz, eval.csv
modal run modal_distance.py::start_all_tasks     # on D(M), D_new(M)
modal run modal_distance.py::download_all_tasks  # distance_M.npz
modal run modal_distance.py::start_all_tasks --probe inf     # on D(inf)
modal run modal_distance.py::download_all_tasks --probe inf  # distance_inf.npz
```

With `--all-tasks`, `distance.py` and `plot_distance.py` use each run's own $M$
tasks ($DD^((M))$, $DD^((M))_"new"$) instead of $DD^((1))$; with `--inf`, both
sweeps use the same $DD^((infinity))$:

```sh
uv run python distance.py runs/full-model runs/full-model-finetune --all-tasks
uv run python plot_distance.py runs/full-model runs/full-model-finetune [prefix] --all-tasks
```

== LLC

Final checkpoint by default (`--step N` for another). About 32k SGLD steps per
run, so use a GPU.

```sh
uv run python llc.py runs/first-test/M64        # one run
uv run python llc.py runs/first-test            # every M*/ in a sweep
uv run python plot_llc_trace.py runs/first-test/M64/llc/step-150000.npz
```

On Modal, for `configs/full-model.toml` and its fine-tuning runs
(`--root full-model-finetune`; at most 4 GPUs at once):

```sh
modal deploy modal_llc.py                    # after every code change
modal run modal_llc.py::calibrate            # SGLD grid sweep on pilots
modal run modal_llc.py::over_time --m 24     # 20 log-spaced checkpoints
modal run modal_llc.py::over_time --m 24 --root full-model-finetune --last 70000
modal run modal_llc.py::download --what calibration
# or --what M24, or --what full-model-finetune/M24
uv run python plot_llc_calibration.py runs/llc-calibration
uv run python plot_llc_over_time.py runs/full-model
uv run python plot_llc_over_time.py runs/full-model-finetune out.png "title"
uv run python plot_llc_pretrain_finetune.py runs/full-model runs/full-model-finetune 24 out.png
```
