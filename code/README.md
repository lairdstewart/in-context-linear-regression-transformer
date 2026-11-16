# code

Spec: `../progress-check/progress-check.typ`.

## Run

```sh
uv run pytest                                               # tests, ~10 s
uv run python run.py configs/smoke.toml                     # 2k steps, ~2 min
caffeinate -i uv run python run.py configs/first-test.toml  # the real run
```

`caffeinate -i` keeps the Mac awake. Rerunning the same command resumes
unfinished runs and skips finished ones.

On a new machine: `uv sync`, `uv run pytest`, then the smoke run (checks speed).

## Parallel runs

All Ms in a config run in a queue, several at a time. `--workers auto` (the
default) first benchmarks 1, 2, 4, ... parallel runs for ~1 min and picks the
fastest; `--workers N` skips that. The device is picked automatically (CUDA,
then MPS, then CPU); override with `--device`.

## Config

Defaults: `Config` in `config.py`. A TOML file in `configs/` overrides any of
them, e.g. `Ms = [64, 128]` for one run per M. Unknown keys are an error.

Resuming refuses if the config changed (except adding Ms).

## Pause

- Ctrl-C: stops. Rerunning restarts from the last 1k-step save, so up to 999
  updates are redone (same data; a resumed smoke run matched an uninterrupted
  one bit for bit on MPS, though MPS doesn't guarantee that).
- Ctrl-Z, then `fg`: pauses and continues without losing anything (same
  terminal only).

## Eval

```sh
uv run python eval.py runs/first-test/M64   # one run
uv run python eval.py runs/first-test       # every M*/ in a sweep
uv run python plot_eval.py runs/first-test/M64
```

Loss (same MSE as training) of every checkpoint on 3 fixed 512-sequence sets:
D(1) (first task only), D(M) (the run's training tasks), D(inf) (fresh
N(0, I) tasks). Sets are rebuilt from `seed_eval`; D(1) and D(inf) are the
same for every M.

t_crit = step minimizing `loss_inf` after Gaussian smoothing in log10(step)
space (σ = 0.1 decade, step 0 excluded); marked by `is_tcrit = 1`. For large
M, `loss_inf` may never rise, so t_crit is just the last step.

## Outputs: `runs/<config name>/M{M}/`

- `config.json`: config of this run (`Ms` = just this M)
- `checkpoints/step-XXXXXX.pt`: weights after XXXXXX updates
- `latest.pt`: model + optimizer + step, for resuming
- `loss.csv`: step, lr, training loss per update
- `eval.csv`: step, loss on D(1), D(M), D(inf), is_tcrit (from `eval.py`)

## Files

- `config.py`: `Config` dataclass, all defaults
- `rng.py`: seeds -> PyTorch generators (same derivation for all seeds)
- `data.py`: task array, eval sets, batch sampling (in memory, from seeds)
- `model.py`: model + tokenization, copied from timaeus-research/icl
- `train.py`: one run (training loop, checkpoints, resume)
- `eval.py`: evaluates checkpoints on the 3 eval sets -> `eval.csv`
- `plot_eval.py`: plots `eval.csv` for one run
- `run.py`: CLI; runs all Ms in parallel workers, benchmark for `--workers auto`
- `tests/`: pytest suite (incl. tiny end-to-end, resume and parallel runs)
