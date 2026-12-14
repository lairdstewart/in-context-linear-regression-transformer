#import "defs.typ": *

= Experimental setup

== Runs over $M$

One independent training run per $M$. Runs differ only in the task set; model
init and all other settings are identical.

Carroll et al. train 24 values of $M$, from 1 to $2^15$ plus $infinity$. That is
too expensive for me, so I train fewer. So far I only use $M = 64$.
#todo[pick the rest of the $M$ values.]

== Checkpoints

I store the full weights $w^M_t$ at each checkpoint step $t in C$, and all seeds
are fixed, so all analysis is decoupled from training.

$C$: steps 0 and $T$, every 1000 steps, and 50 log-spaced steps per decade (260
in total), so $|C| = 363$ per run. For the 172k model one checkpoint is 0.7 MB
(float32 weights), about 250 MB per run. Carroll et al. save every 100 steps and
at 1000 log-spaced steps, 2203 in total.
#todo[why sparser.]

== Differences from Carroll et al.

Intentional differences from Carroll et al. (2025) and the choices made where
the paper is ambiguous.

=== Model and training

These change the trained models.

- Model size: 172k instead of 2.65M parameters.
- No $M = infinity$ run: My experiments don't study generalization or
  performance on held-out tasks, so no model is trained on $q_infinity (S)$.
  `Config` only accepts $1 <= M <= 2^15$. $DD^((infinity))$ is still used for
  evaluation.
- Subset of $M$: Training and LLC estimation for all 24 values of $M$ is too
  expensive, so I use a subset.
- Learning-rate indexing: Carroll A.3 says the learning rate "increases linearly
  from 0 to 0.003 over the first 50k steps and remains constant thereafter" but
  not which update gets which value. icl steps a PyTorch scheduler after each
  update, so update $t$ uses the value after $t - 1$ scheduler steps, and its
  warmup (`OneCycleLR`) reaches the peak after $"warmup" - 1$ scheduler steps.
  With that convention and Carroll's start at 0,
  $eta_t = eta dot min(1, (t - 1) slash 49999)$: update 1 has learning rate 0
  and update 50,000 is the first at 0.003. icl's own schedule (`OneCycleLR`, 50%
  warmup from $eta slash (T slash 2 - 1)$, then linear decay) is not used, since
  Carroll's differs.

=== Analysis and plots

These don't affect training or the trained models, only what is saved and how
results are computed and plotted afterwards.

- Sparser checkpoints: $|C| = 363$ vs. 2203. Storage and every post hoc analysis
  (eval, PCA, LLC) scale with $|C|$. In float32, 2203 checkpoints are
  $approx 1.5$ GB per run for the 172k model and $approx 23$ GB per run for the
  2.65M model. Carroll App. C.4 finds PCA on the full $C$ similar to PCA on the
  log-spaced checkpoints alone.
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
