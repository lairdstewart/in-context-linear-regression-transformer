# code

Spec, outputs layout, file overview: `../docs/main.typ`.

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

What it computes: `../docs/evaluation.typ`.
