#import "defs.typ": *

= Trajectory PCA

Following Carroll et al. (Sec. 4), post hoc from saved checkpoints, like
Evaluation.

== Features: a model as a vector of predictions

Run the model with weights $w$ on the fixed eval set $DD^((1))$ ($B = 512$
sequences) and keep every prediction $hat(y)_k$, $k = 1, ..., K$, of every
sequence. Concatenated, these give one vector
$
  f(DD^((1)), w) in RR^(B K) quad (B K = 8192).
$
These are raw predictions, not errors, so two checkpoints with the same loss can
still be far apart. $DD^((1))$ is used because it is in-distribution for every
$M$ and identical across runs (@eval-sets).

== Joint PCA

One row $f(DD^((1)), w^M_t)$ per checkpoint $t in C$ and per $M$ in the sweep,
stacked into one matrix $F in RR^(|cal(M)| |C| times B K)$, where $cal(M)$ is
the set of $M$s. Mean-center the columns and take the top $v$ principal
components. All runs share this one basis, so their trajectories can be compared
directly.

Each run then becomes a curve in $RR^v$,
$
  gamma_M (t) = "projection of" f(DD^((1)), w^M_t) "onto the top" v "PCs",
$
plotted as PC$i$ vs. PC$j$ (one curve per $M$) and as PC$i$ vs. $t$. For
plotting, each run's PC curves are smoothed after the PCA with the same Gaussian
as the loss curves ($sigma = 0.1$ decade in $log_10 ("step")$; Carroll App. D
smooths the same way, with their $sigma = 20$).

== What to look for

Carroll et al. find PC1 tracks loss on $DD^((1))$ ("development time") and PC2
tracks dMMSE vs. ridge: below the task diversity threshold, trajectories move
toward ridge and then turn back toward dMMSE, with the turn near $tcrit(M)$.

PCA of any time series tends to produce smooth, Fourier-like components, so
turning points alone are not evidence. They count only when they match the
$DD^((infinity))$ loss (Carroll App. C.1).

== Storage

Predictions are computed once per run and stored next to `eval.csv`
(`preds_1.npz`, $|C| times B K$ floats, about 12 MB per run). PCA is computed
over a whole sweep, since it needs every $M$ at once (`pca.npz` in the sweep
directory). It can be fit on all of $C$ or only the log-spaced steps; either way
every checkpoint is projected.

== Distance to ridge and dMMSE <distance>

PC2 tracks ridge vs. dMMSE only approximately, and fine-tuning has a large
component outside the pre-training PCs. Since the axis of interest is known, we
also measure it directly: the L2 distance between a checkpoint's prediction
vector and an idealized predictor $g$ encoded the same way,
$
  Delta(w, g) = norm(f(DD, w) - g(DD))_2 .
$
Carroll Fig. 1 (bottom left) shows this only at $tcrit(M)$ and at the end of
training; we compute it at every checkpoint. The question is whether fine-tuning
passes back through ridge, as close as pre-training did at $tcrit(M)$, or takes
another route.

Probe sets:

- Pre-training: $DD^((1))$, as for the PCA.
- Fine-tuning: $DD^((1))_"new"$, 512 sequences on the first new task, which
  every fine-tuning task set contains. It has the same inputs and noise as
  $DD^((1))$; only the task differs.

Plots (log step, linear distance):

- Two panels, pre-training on $DD^((1))$ and fine-tuning on $DD^((1))_"new"$.
  Per $M$: distance to ridge and to dMMSE#sub[$M$] (over the pre-training tasks,
  or the new tasks for fine-tuning), smoothed as above, with a dot at
  $tcrit(M)$.
- The same two panels on each run's own $M$ tasks: $DD^((M))$ (512 sequences,
  tasks drawn uniformly from the $M$ tasks) for pre-training, and
  $DD^((M))_"new"$ (the $M$ new tasks, same inputs and noise) for fine-tuning.
- Fine-tuning only, on $DD^((1))_"new"$: per $M$, distance from each checkpoint
  to that $M$'s pre-training checkpoint at $tcrit(M)$. A dip close to 0 means
  fine-tuning passes back through the same point, not just equally close to
  ridge.

#todo[which $M$s go into one PCA; $v$ (Carroll: 2, and 4 in App. C.3); all of
  $C$ or only the log-spaced steps (Carroll App. C.4: this changes the result).]
