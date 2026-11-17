#import "defs.typ": *

= Evaluation

Post hoc, from saved checkpoints; training is untouched (`code/eval.py`).

== Eval sets

Three fixed sets of 512 sequences each, rebuilt from (`seed_eval`, key):

#figure(
  spec(
    (auto, auto, auto),
    ("Set", "Tasks", "Key"),
    $DD^((1))$,
    [$tk_1$ only],
    [1],
    $DD^((M))$,
    [$TT_M$ (the run's training tasks)],
    [$M$],
    $DD^((infinity))$,
    [fresh $Nrm(0, I_D)$ per sequence],
    [0],
  ),
  caption: [Eval sets.],
)

Keying by $M$ makes $DD^((1))$ and $DD^((infinity))$ identical across runs, and
$DD^((M=1)) = DD^((1))$ exactly.

== Loss

Same as training: MSE, mean over sequences and all $K$ positions. Model on CPU,
`eval()` mode, no grad.

== Critical time $tcrit(M)$

$tcrit(M)$ = step minimizing the $DD^((infinity))$ loss after Gaussian smoothing
in $log_10 ("step")$ space, $sigma = 0.1$ decade (kernel-weighted average over
actual step values, not checkpoint index). Step 0 is excluded. For large $M$ the
loss may never rise, so $tcrit(M)$ is just the last step.

Carroll uses $sigma = 20$, unitless, likely checkpoint index; that narrows late
in training as linear checkpoints dominate. Ours stays constant on the log
x-axis; 0.1 decade $approx$ Carroll's width early in training.

== Plots

`plot_eval.py`: the three losses vs. step (log-log), raw and smoothed
$DD^((infinity))$ loss, a vertical line at $tcrit(M)$, and a horizontal line at
$sigma^2$ (noise floor; loose, since unreachable at $k = 1$).

#todo[one figure with $DD^((infinity))$ loss for every $M$ (Carroll Fig. 1a).]
