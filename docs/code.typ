#import "defs.typ": *

= Code architecture

How to run things: `code/README.md`.

== Data: nothing on disk

All data is generated on CPU from seeds and held in memory only. Each seed goes
through `rng.derive_seed` (numpy `SeedSequence`), so `(seed, key)` pairs give
independent streams.

#figure(
  spec(
    (auto, auto, auto),
    ("Object", "Generated from", "Notes"),
    [Task array],
    [`seed_tasks`],
    [$2^15 times D$ (1 MB). $TT_M$ = first $M$ rows, which gives the nesting.],

    [Training batch $t$],
    [(`seed_train`, $t$)],
    [Rebuilt per update, so resuming reproduces the same data.],

    [Eval sets],
    [(`seed_eval`, key)],
    [Key $= M$ for $DD^((M))$, $0$ for $DD^((infinity))$. See Evaluation.],

    [Model init],
    [`seed_init`],
    [Same for all $M$.],
  ),
  caption: [Sources of randomness.],
)

$M = infinity$ is `tasks=None`: a fresh $Nrm(0, I_D)$ task per sequence.

== Config

Defaults: `Config` in `code/config.py`. A TOML file in `code/configs/` overrides
any of them; unknown keys are an error. `Ms` lists the task diversities; each
$M$ becomes its own run. Resuming refuses if the config changed, except for
adding $M$s.

== Outputs: `code/runs/<config name>/M{M}/`

- `config.json`: config of this run (`Ms` = just this $M$)
- `checkpoints/step-XXXXXX.pt`: weights after XXXXXX updates
- `latest.pt`: model + optimizer + step, for resuming (every 1k steps)
- `loss.csv`: step, lr, training loss per update
- `eval.csv`: step, loss on $DD^((1)), DD^((M)), DD^((infinity))$, is_tcrit
  (from `eval.py`)

== Files (`code/`)

- `config.py`: `Config` dataclass, all defaults
- `rng.py`: seeds $->$ PyTorch generators
- `data.py`: task array, training batches, eval sets
- `model.py`: model + tokenization, copied from timaeus-research/icl
- `train.py`: one run (training loop, checkpoints, resume)
- `run.py`: CLI; runs all $M$s of a config in parallel workers
- `eval.py`: evaluates checkpoints $->$ `eval.csv`
- `plot_eval.py`, `plot_loss.py`: plots for one run
- `tests/`: pytest suite (incl. tiny end-to-end, resume, parallel runs)
