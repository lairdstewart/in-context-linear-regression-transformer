#import "defs.typ": *

= Experimental setup

== Runs over $M$

One independent training run per $M$. Runs differ only in the task set; model
init and all other settings are identical.

Carroll et al. train 24 values of $M$, from 1 to $2^15$ plus $infinity$. That is
too expensive for me, so the main runs (`configs/full-model.toml`, 2.65M model)
use $M = 16, 24, 32, 46, 64, 90$.

== Checkpoints

I store the full weights $w^M_t$ at each checkpoint step $t in C$, and all seeds
are fixed, so all analysis is decoupled from training.

$C = C_"linear" union C_"log"$ with $C_"linear" = {0, Delta, 2 Delta, ..., T}$
and $C_"log" = {floor(T^(j slash (N-1))) : j = 0, ..., N-1}$ (Carroll A.4). The
main runs use Carroll's $Delta = 100$ and $N = 1000$, so $|C| = 2203$. One 2.65M
checkpoint is 10.6 MB (float32 weights), $approx 23$ GB per run, kept on the
Modal Volume `icl-runs`. The 172k test runs used $Delta = 1000$ and $N = 260$,
$|C| = 363$.

== Fine-tuning

*Question.* A model trained at intermediate task diversity $M$ first learns
ridge regression and later switches to memorizing its $M$ tasks. If we then
train it on $M$ tasks it has never seen, does it return to ridge regression
before memorizing the new tasks, or does it go straight to memorization? And how
long do these transitions take compared with the same transitions during
pre-training?

*Setup.* For each of the six runs, we take the final checkpoint and continue
training on $M$ freshly sampled tasks, keeping the task count the same as in
pre-training. We reset the Adam optimizer and rerun the pre-training
learning-rate schedule from the start. These three choices make the fine-tuning
run match pre-training in everything except the starting weights, so the
existing pre-training run serves as an apples-to-apples baseline for the timing
of each developmental milestone. Resetting the optimizer and the learning rate
also mirrors how fine-tuning is done in practice.

*Length.* Training continues until the loss stops changing appreciably, measured
on either the training loss or the $DD^((infinity))$ loss.

*Measurements.* We save checkpoints on the same schedule as pre-training,
counted from the first fine-tuning step: every 100 steps plus log-spaced steps,
restarting at step 0 rather than continuing from the pre-training step count.
This puts fine-tuning milestones on the same time axis as pre-training
milestones. We evaluate each checkpoint on $DD^((infinity))$ and on $DD^((M))$
for both the original and the new tasks. $DD^((1))$ is not used: its task is one
of the original $M$ tasks, so after fine-tuning it measures nothing that
$DD^((M))$ on the original tasks doesn't. It is still computed, since every
run's `eval.csv` has that column.

== Fine-tuning runs

`configs/full-model-finetune.toml` implements the plan above. It equals
`configs/full-model.toml` except for the following.

- Starting weights: the step-150k checkpoint of the same $M$ in `full-model`.
  Fine-tuning step 0 is that checkpoint.
- New tasks: the first $M$ rows of a second task array, drawn like the first
  from $Nrm(0, I_D)$ but with its own seed (`seed_new_tasks`). Training batches
  also use a new seed, so they share no randomness with pre-training.
- Stopping rule: every 10k steps, starting at step 70k, compare the mean
  training loss over the last 10k steps with the mean over the 10k steps before,
  and do the same for the $DD^((infinity))$ loss, which is logged every 100
  steps during training. Training stops once both have changed by less than 1%.
  Step 70k is the first point where both windows fall after the 50k warmup,
  since the learning rate is still rising during warmup. Training stops at 300k
  steps (twice pre-training) regardless, which bounds the cost.

The stopping rule is fixed before seeing any fine-tuning results so that it
cannot be tuned to them. For reference, pre-training's $DD^((infinity))$ loss
still drifts by about 1% per 25k steps late in training, so the 1% tolerance
over 10k steps reads that drift as a plateau.

== Differences from Carroll et al.

Intentional differences from Carroll et al. (2025) and the choices made where
the paper is ambiguous.

=== Model and training

These change the trained models.

- No $M = infinity$ run: My experiments don't study generalization or
  performance on held-out tasks, so no model is trained on $q_infinity (S)$.
  `Config` only accepts $1 <= M <= 2^15$. $DD^((infinity))$ is still used for
  evaluation.
- Subset of $M$: Training and LLC estimation for all 24 values of $M$ is too
  expensive, so I use a subset.

=== Analysis and plots

These don't affect training or the trained models, only what is saved and how
results are computed and plotted afterwards.

- Smoothing: $tcrit(M)$ is the step with the lowest $DD^((infinity))$ loss.
  Before finding it, the loss curve is smoothed with a Gaussian kernel so that
  noise doesn't decide the minimum. Carroll uses a standard deviation of 20 and
  gives no unit (probably 20 checkpoints). I use 0.1 of a decade in
  $log_10("step")$, which is the same width everywhere on the log-scale plots.
  The two are about equal early in training; late in training, 20 of Carroll's
  checkpoints span only $approx 2000$ steps, so mine is much wider there.
- $tcrit(M)$ excludes step 0: Smoothing is in $log_10 ("step")$, which is
  undefined at 0. Carroll reports $tcrit(1) = 0$, so for $M = 1$ I report step 1
  instead.
- LLC update: Carroll eq. 14 has no minus sign and uses $gamma slash 2$, which
  contradicts the posterior of eq. 9 (likely a typo). I use Hoogland's update,
  which samples that posterior (see Evaluation).
- LLC data: Carroll doesn't say which data SGLD batches and $ell_n (w^*)$ use. I
  follow Hoogland: fresh $q_M$ batches, and a fixed set of $2^17$ sequences.
- LLC only on final checkpoints, not over training (Carroll App. G).
