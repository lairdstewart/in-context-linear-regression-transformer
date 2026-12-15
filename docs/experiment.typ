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

Planned, not yet implemented. Each pre-trained model ends up memorizing its $M$
training tasks. Fine-tuning asks whether the model returns to ridge regression
before it memorizes a new set of tasks, or goes straight to memorizing them, and
how long each transition takes compared with the same transition in
pre-training.

Starting from the final checkpoint (step 150,000) of each main run, training
continues on $M$ new tasks $TT'_M$, sampled from $Nrm(0, I_D)$ like the original
ones. Because the tasks are continuous Gaussian draws, they almost surely differ
from the original tasks. The task count stays $M$ rather than $N < M$, so the
fine-tuning data is as diverse as the pre-training data. Adam and the
learning-rate schedule are both reset, so the run starts like pre-training, with
a fresh optimizer and the 50k-step warmup to 0.003. This mirrors fine-tuning in
practice. All three choices make fine-tuning an apples-to-apples comparison with
pre-training, so that differences in when the developmental milestones occur
come from the starting weights alone.

Training continues until the training loss or the $DD^((infinity))$ loss stops
changing appreciably. Checkpoints use the same schedule as pre-training, and
evaluation uses $DD^((infinity))$ (so the $DD^((infinity))$ loss plot can be
continued past pre-training) and $DD^((M))$ on the new tasks.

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
