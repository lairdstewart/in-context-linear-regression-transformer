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

#todo[which $M$s go into one PCA; $v$ (Carroll: 2, and 4 in App. C.3); all of
  $C$ or only the log-spaced steps (Carroll App. C.4: this changes the result).]
