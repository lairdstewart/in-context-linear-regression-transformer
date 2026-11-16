# Eval plan: D(1), D(M), D(∞)

Spec: `docs/training-details.typ` §Evaluation. Loss of run M at step t on each
of 3 fixed 512-sequence sets, computed post hoc from saved checkpoints. Training
is untouched.

## Data (`config.py`, `data.py`)

- Config: `seed_ood` → `seed_eval`, `ood_eval_size` → `eval_size` (512).
- Replace `make_ood_eval_set` with:

  ```python
  def make_eval_set(
      cfg: Config, tasks: torch.Tensor | None, key: int
  ) -> tuple[Tensor, Tensor]:  # xs, ys
      gen = make_generator(cfg.seed_eval, key)
      ...sample_batch(tasks, cfg.eval_size, gen, ...)
  ```

  | set  | `tasks`          | `key` |
  | ---- | ---------------- | ----- |
  | D(1) | `task_array[:1]` | 1     |
  | D(M) | `task_array[:M]` | M     |
  | D(∞) | `None`           | 0     |

- Keyed by M, so D(M=1) = D(1) exactly, and D(1), D(∞) are identical across
  runs.
- Independent of training: `seed_train` is a different seed.
- **Resume breakage**: existing `config.json`s have the old keys, and unknown
  keys are an error. edit its `config.json` by hand.

## `eval.py <dir>`

- `<dir>` is one run (`runs/x/M64`) or a sweep (`runs/x`, loops over `M*/`).
- Per run:
  1. `cfg = Config.load_json(dir/"config.json")`, `M = cfg.Ms[0]`.
  2. Build the 3 eval sets once.
  3. `make_model(cfg)`, on CPU (reproducible, and fast enough).
  4. For each `checkpoints/step-*.pt` not yet in `eval.csv`, in step order:
     `load_state_dict`, `model.eval()`, `torch.no_grad()`, then for each set
     `F.mse_loss(model(xs, ys), ys)`. Same loss as training: mean over B and all
     k positions.
  5. Merge with existing rows, recompute t_crit over all rows, and rewrite
     `eval.csv` (`step,loss_1,loss_M,loss_inf,is_tcrit`) sorted by step.
     Rewrite, not append: t_crit can move as checkpoints arrive.
- Rerun-safe: skips steps already present, so you can run it mid-training to
  catch up. `*.pt.tmp` (in-progress saves) don't match the glob.
- Gaussian smoothing in log10(step) space, σ = 0.1 decade (kernel-weighted
  average using actual step values, not checkpoint index). Step 0 excluded
  (log undefined). Carroll uses σ = 20, unitless, likely checkpoint index; that
  narrows late in training as linear checkpoints dominate. Ours stays constant
  on the log x-axis. σ = 0.1 decade ≈ Carroll's width early in training.
- t_crit = step minimizing `loss_inf` after Gaussian smoothing.
- add a boolean column to eval.csv and make it 1 for the critical point.
- have a cli loading bar (KISS) for tracking progress

## `plot_eval.py <run dir>`

- Reads `eval.csv`. 3 curves vs step, log x and log y.
- Faint raw `loss_inf` plus its smoothed curve. Vertical line at t_crit.
- Horizontal line at σ² = 0.125 (noise floor; not reachable at k = 1, so loose).
- Later: one figure with `loss_inf` for every M (Carroll Fig. 1a).

## Tests (`tests/`)

- `make_eval_set`: same output on repeated calls; D(1) uses one task; D(M=1)
  equals D(1); D(∞) differs from D(M).
- `eval.py` on the tiny end-to-end run: one row per checkpoint, rerun adds no
  rows, deleting a row and rerunning restores it.
- t_crit: synthetic curve with known min, recovered after smoothing.
