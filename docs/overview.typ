#import "defs.typ": *

= Overview

Read this first. It says what the project is and where it stands; the other
chapters hold the details.

== Goal

A course project (NYU CSCI-GA 3033) on the learning dynamics of in-context
linear regression transformers. The project extends Carroll et al. 2025, which
builds on Raventós et al. 2023. A transformer is trained on sequences
$(x_1, y_1, ..., x_K, y_K)$ with $y_k = tk^top x_k + epsilon_k$, where each
sequence's task $tk$ is drawn from a fixed set of $M$ tasks (the task
diversity). For intermediate $M$, the model first learns ridge regression, which
generalizes to new tasks, and later switches to memorizing the $M$ tasks
($"dMMSE"_M$). Carroll et al. study this with the $DD^((infinity))$ loss,
trajectory PCA and the local learning coefficient (LLC).

The proposal planned to fine-tune the final models on a new set of $N < M$
tasks. The current plan uses $M$ new tasks instead (see Experimental setup):
does the model return to ridge regression before memorizing them, and how fast?
The Proposal chapter at the end is the best short introduction; read it next.

== Current plan

As of 2026-12-15 the goal is to replicate Carroll et al. 2025 faithfully.
Carroll is the primary source; where Carroll is silent, Hoogland et al.'s code
(`timaeus-research/icl`) is the secondary source. Differences from Carroll are
listed in Experimental setup. The fine-tuning extension is planned (see
Experimental setup) but not implemented.

How this differs from the proposal:

- Compute is Modal (at most 10 GPUs at once), not NYU's cluster, with a budget
  of under \$100 for the whole project.
- 6 task diversities, $M = 16, 24, 32, 46, 64, 90$ (the proposal planned 5;
  Carroll uses 24).
- Fine-tuning uses $M$ new tasks, not $N < M$.
- LLC estimation was added. It runs on final checkpoints only, not over
  training.

== Status

- Done: training pipeline, evaluation and trajectory PCA, tested with the 172k
  model on a laptop (see the Progress check chapter); LLC estimation.
- Running: the 2.65M model (`configs/full-model.toml`) for the 6 values of $M$
  on Modal, one L40S each, launched 2026-12-15, saving Carroll's 2203
  checkpoints per run to the Volume `icl-runs`.
- Next target: Carroll Fig. 1 top left, the $DD^((infinity))$ loss over training
  for every $M$ (`plot_eval_sweep.py`).
