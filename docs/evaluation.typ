#import "defs.typ": *

= Evaluation

Post hoc, from saved checkpoints; training is untouched (`code/eval.py`). Eval
sets: @eval-sets.

Fine-tuning runs add a `loss_M_new` column, $DD^((M))$ on the new tasks.

== Loss

Same as training: MSE, mean over sequences and all $K$ positions. Model on CPU,
`eval()` mode, no grad.

== Loss at initialization

At init $hat(y)_k approx 0$, so loss $approx EE[y_k^2]$. Write
$y_k = tk^top x_k + epsilon_k$, $epsilon_k tilde Nrm(0, sigma^2)$ independent of
$x_k$. For fixed $tk$:
$
  EE[y_k^2] = underbrace(EE[(tk^top x_k)^2], norm(tk)^2)
  + underbrace(2 EE[epsilon_k] EE[tk^top x_k], 0)
  + underbrace(EE[epsilon_k^2], sigma^2)
  = norm(tk)^2 + sigma^2,
$
using $EE[x_k x_k^top] = I_D$. So each set starts at its mean $norm(tk)^2$ plus
$sigma^2$. Under $Nrm(0, I_D)$, $EE norm(tk)^2 = D = 8$ with standard deviation
$sqrt(2D)$; a mean over $M$ tasks has standard deviation $sqrt(2D slash M)$
($0.5$ at $M = 64$).

Example (`seed_tasks = 2`): $TT_64$ has mean $norm(tk)^2 = 8.66$, so $DD^((64))$
starts at $approx 8.8$ vs. $approx 8.1$ for $DD^((infinity))$. The gap is which
tasks were drawn, not learning.

== Critical time $tcrit(M)$

$tcrit(M)$ = step minimizing the $DD^((infinity))$ loss after Gaussian smoothing
in $log_10 ("step")$ space, $sigma = 0.1$ decade (kernel-weighted average over
actual step values, not checkpoint index). Step 0 is excluded. For large $M$ the
loss may never rise, so $tcrit(M)$ is just the last step.

Carroll uses $sigma = 20$, unitless, likely checkpoint index; that narrows late
in training as linear checkpoints dominate. Ours stays constant on the log
x-axis; 0.1 decade $approx$ Carroll's width early in training.

== Plots

`plot_eval.py`: $DD^((M))$ and $DD^((infinity))$ loss vs. step (log $x$, linear
$y$, as in Carroll Fig. 1a), each raw (faint) and smoothed ($sigma = 0.1$
decade), with a dot at $tcrit(M)$ on the smoothed $DD^((infinity))$ curve.
$DD^((1))$ is in `eval.csv` but not plotted.

`plot_eval_sweep.py`: smoothed and raw $DD^((infinity))$ loss vs. step for every
$M$ in a sweep on one figure (Carroll Fig. 1a), colored by $M$ as in
`plot_pca.py`, with a dot at each $tcrit(M)$.

== Local learning coefficient (LLC)

`code/llc.py`, on the final checkpoint of each run. Copies Carroll App. F; where
Carroll is silent, copies Hoogland et al.'s code (timaeus-research/icl @
5baf730, `src/icl/analysis/`). The SGLD optimizer (`code/sgld.py`) is
Hoogland's.

$
  hat(lambda)(w^*) = n beta (EE_(w|w^*, gamma)[ell_n (w)] - ell_n (w^*)),
  quad p(w) prop exp(-n beta ell_n (w) - gamma / 2 norm(w - w^*)^2)
$

$C$ chains start at $w^*$. Each step draws a fresh batch of $m$ sequences from
$q_M$ and updates
$
  Delta w = -epsilon / 2 (n beta nabla ell_m (w) + gamma (w - w^*))
  + sqrt(epsilon) thin Nrm(0, I).
$
The expectation is the mean batch loss over all chains and draws (the loss of
each batch before its update). $ell_n (w^*)$ is the mean loss on a fixed set of
$2^17$ sequences from $q_M$. Loss: MSE as in training.

#figure(
  spec(
    (auto, auto, auto),
    ("Symbol", "Value", "Source"),
    [$C$],
    [8 chains],
    carroll,
    [Burn-in, draws],
    [2500, 1500 steps per chain],
    carroll,
    [$n beta$],
    [30],
    carroll,
    [$epsilon$],
    [$5 times 10^(-5)$],
    carroll,
    [$gamma$],
    [0.01],
    carroll,
    [$m$],
    [1024],
    carroll,
    [SGLD batches],
    [fresh from $q_M$],
    icl,
    [$ell_n (w^*)$ set],
    [$2^17$ sequences from $q_M$],
    icl,
  ),
  caption: [LLC hyperparameters (`LLCConfig` in `llc.py`).],
)

Seeds: `LLCConfig.seed` mixed with 0 for the $ell_n (w^*)$ set, with $(1, c)$
for chain $c$'s batches and $(2, c)$ for its noise.

Output: `runs/<name>/M{M}/llc/step-XXXXXX.npz` with the LLC, per-chain LLCs,
$ell_n (w^*)$ and every chain's loss trace (burn-in included).
`plot_llc_trace.py` plots the traces with $ell_n (w^*)$ and the end of burn-in
(Carroll Fig. F.2).

== Results: full model

`configs/full-model.toml`: 2.65M model, $M = 16, 24, 32, 46, 64, 90$, all 2203
checkpoints per run (trained 2026-12-15 on Modal).

#figure(
  image("figures/full-model-dinf.png", width: 100%),
  caption: [$DD^((infinity))$ loss vs. step, raw (faint) and smoothed, with
    $tcrit(M)$. Compare Carroll Fig. 1 (top left).],
)

#figure(
  table(
    columns: 7,
    [$M$], [16], [24], [32], [46], [64], [90],
    [$tcrit(M)$, ours], [2.25k], [2.66k], [3.03k], [4.39k], [5.44k], [10.60k],
    [$tcrit(M)$, Carroll],
    [2.57k],
    [3.03k],
    [3.18k],
    [3.30k],
    [9.20k],
    [12.54k],
  ),
  caption: [Critical times. Carroll's are from their App. B.2 table; they use a
    different smoothing kernel (see above).],
)
