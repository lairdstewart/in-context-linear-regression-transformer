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

`plot_finetune.py`: the same $DD^((infinity))$ plot for pre-training and
fine-tuning side by side, the same curves continued on one axis (fine-tuning
step $t$ at the last pre-training step plus $t$), and one panel per $M$ with the
fine-tuning $DD^((infinity))$ loss and $DD^((M))$ loss on the original and the
new tasks. Dashed lines mark the loss of predicting 0 on each eval set, the mean
of $y_k^2$ over the set. It differs between sets because it depends on the norms
of their tasks (see Loss at initialization).

== Local learning coefficient (LLC)

`code/llc.py` (one checkpoint) and `code/modal_llc.py` (many checkpoints on
Modal). Copies Carroll App. F; where Carroll is silent, copies Hoogland et al.'s
code (timaeus-research/icl @ 5baf730, `src/icl/analysis/`). The SGLD optimizer
(`code/sgld.py`) is Hoogland's.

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
    [SGLD matmuls on GPU],
    [TF32],
    [ours],
  ),
  caption: [LLC hyperparameters (`LLCConfig` in `llc.py`).],
)

On a GPU, SGLD runs with TF32 matrix multiplies and `torch.compile`, which
together make it about 1.8 times faster; $ell_n (w^*)$ is always computed in
full fp32.

Seeds: `LLCConfig.seed` mixed with 0 for the $ell_n (w^*)$ set, with $(1, c)$
for chain $c$'s batches and $(2, c)$ for its noise.

Output: `runs/<name>/M{M}/llc/step-XXXXXX.npz` with the LLC, per-chain LLCs,
$ell_n (w^*)$ and every chain's loss trace (burn-in included).
`plot_llc_trace.py` plots the traces with $ell_n (w^*)$ and the end of burn-in
(Carroll Fig. F.2).

== Results: fine-tuning

`configs/full-model-finetune.toml`, run 2026-12-15 on Modal (see Experimental
setup). Every run stopped at the plateau rule, between 70k and 90k steps: 80k,
70k, 90k, 70k, 80k and 80k for $M = 16, 24, 32, 46, 64, 90$.

#figure(
  image("figures/full-model-finetune-dinf.png", width: 100%),
  caption: [$DD^((infinity))$ loss vs. step, pre-training (left, as in the
    previous figure) and fine-tuning (right), with $tcrit(M)$. Both phases count
    steps from their own start. Dashed: loss of predicting 0.],
)

#figure(
  image("figures/full-model-finetune-continued.png", width: 100%),
  caption: [The previous figure on one log $x$-axis: fine-tuning step $t$ is
    plotted at 150k + $t$ (dotted line). Each phase is smoothed separately.
    Dashed: loss of predicting 0.],
)

#figure(
  image("figures/full-model-finetune-losses.png", width: 100%),
  caption: [Fine-tuning: smoothed $DD^((infinity))$ loss and $DD^((M))$ loss on
    the original and the new tasks. Dashed, same colors: loss of predicting 0 on
    each set.],
)

#figure(
  table(
    columns: 7,
    [$M$], [16], [24], [32], [46], [64], [90],
    [$tcrit(M)$, pre-training],
    [2.25k],
    [2.66k],
    [3.03k],
    [4.39k],
    [5.44k],
    [10.60k],

    [$tcrit(M)$, fine-tuning],
    [1.81k],
    [1.31k],
    [1.57k],
    [2.07k],
    [2.28k],
    [2.04k],

    [Min. $DD^((infinity))$, pre-training],
    [5.19],
    [4.53],
    [4.28],
    [3.87],
    [3.79],
    [3.74],

    [Min. $DD^((infinity))$, fine-tuning],
    [7.18],
    [6.37],
    [5.93],
    [5.13],
    [4.76],
    [4.39],
  ),
  caption: [Critical time and the smoothed $DD^((infinity))$ loss there.],
)

For every $M$, the $DD^((infinity))$ loss falls and then rises again during
fine-tuning, so the model partly returns toward a solution that generalizes
before it memorizes the new tasks. The return is partial: the minimum is higher
than in pre-training for every $M$, and further from it for smaller $M$. It also
comes sooner: $tcrit(M)$ is 1.3k to 2.3k steps, against 2.3k to 10.6k in
pre-training. The loss on the original tasks rises to about the
$DD^((infinity))$ level while the loss on the new tasks falls, so the original
tasks are forgotten.

== LLC over pre-training

We plot the LLC over pre-training for $M = 24$. The LLC gives a more direct view
of the ridge-to-memorization transition than the rise and fall of the
$DD^((infinity))$ loss. The other values of $M$ are left out to save compute.

We use 20 checkpoints log-spaced from step 100 to step 150k, taking the nearest
saved checkpoint to each target step, and Carroll's SGLD setting (table above)
for all of them. Every loss trace is saved, so any point can be checked
afterward.

The plot shows LLC against training step on a log x-axis, in the color of
$M = 24$ in the $DD^((infinity))$ figure, with $tcrit(24)$ marked.

Each estimate takes about 10 minutes on one L40S (about \$0.35), so the 20
estimates cost about \$7.

=== Calibration

The sweep (`modal_llc.py::calibrate`) covers Carroll's grid, $epsilon in
{10^(-6), 3 times 10^(-6), ..., 10^(-3)}$ and $n beta in {10, 30, 100, 300,
  1000}$, with 2 chains of 500 burn-in and 1000 draws per grid point. The pilots
are $M = 16$ and $M = 90$ at steps 500 (before the $DD^((infinity))$ minimum),
5000 (near $tcrit(M)$) and 150k (the end).

#figure(
  image("figures/llc-calibration.png", width: 100%),
  caption: [LLC estimate against $epsilon$ for each $n beta$ (dots: the two
    chains; line: their mean). Missing points are chains that diverged. Compare
    Carroll Fig. F.1.],
)

No grid point plateaus cleanly on every pilot. At step 5000 the LLC nearly
levels off between $epsilon = 10^(-5)$ and $3 times 10^(-5)$ for $n beta <= 100$
(it rises 8 to 11% at $n beta = 30$). At step 500 it still rises about 30% over
the same range. At $epsilon = 10^(-4)$ the chains disagree, spike or diverge. At
step 150k the LLC keeps growing with $epsilon$, because with 1500 steps the
traces are still rising for every $n beta >= 30$. Only $n beta = 10$,
$epsilon = 10^(-4)$ plateaus on all six pilots, but it is the hottest posterior
in the grid: its chains climb to a batch loss of about 15, and its LLC barely
changes between checkpoints (76 to 130).

We therefore keep Carroll's setting ($n beta = 30$, $epsilon = 5 times
10^(-5)$, 2500 burn-in and 1500 draws). Its $epsilon$ lies between the last
well-behaved grid value ($3 times 10^(-5)$) and the first unstable one
($10^(-4)$), so the sweep neither confirms nor rules it out. With the full
burn-in, its traces level off on $M = 46$ at steps 500, 4400 and 150k. The LLCs
there are 144, 250 and 210, and the standard deviation over the 8 chains is
6.5%, 3.4% and 1.5% of the LLC. The step-500 traces still drift by a few percent
during the draws.

=== Result

#figure(
  image("figures/llc-over-time-M24.png", width: 100%),
  caption: [LLC over pre-training for $M = 24$. Error bars: standard deviation
    over the 8 chains. Dotted line: $tcrit(24)$; circle: the checkpoint nearest
    it.],
)

The LLC is flat at about 100 for the first 200 steps, then roughly triples to a
peak of 311 at step 10k, about four times $tcrit(24)$. It then falls steadily to
195 at step 150k, 37% below the peak. The chains agree to within 10% of the LLC
at every checkpoint. At steps 100k and 150k the traces still rise by 5 to 8%
during the draws, so those two values are probably slight underestimates.

== LLC over fine-tuning

We plot the LLC over the $M = 24$ fine-tuning run in the same way as over
pre-training: Carroll's SGLD setting, 8 chains, and 20 checkpoints log-spaced
from step 100 to the run's final step, 70k. The data distribution is the
fine-tuning one ($M$ new tasks). Fine-tuning ran for half as many steps as
pre-training, so the targets are spaced slightly closer on a log axis. The 20
estimates cost about \$7.

#figure(
  image("figures/llc-over-finetune-M24.png", width: 100%),
  caption: [LLC over fine-tuning for $M = 24$. Error bars: standard deviation
    over the 8 chains. Dotted line: $tcrit(24)$ of fine-tuning; circle: the
    checkpoint nearest it.],
)

The LLC starts near 0, although the weights at step 100 are almost the final
pre-training weights, whose LLC on the old tasks is 195. On the new tasks these
weights are far from a minimum: the SGLD traces at step 100 stay around
$l_n(w^*)$ instead of rising above it, and three of the 8 chains average below
it. The LLC estimate assumes $w^*$ is a local minimum, so the values before
about step 800 are not meaningful as LLCs. From step 800 to step 50k the
standard deviation over chains is under 3% of the LLC; at step 70k it is 7%,
from one chain 16% above the mean. The LLC rises through $tcrit(24)$ (76 at step
1.1k) to a peak of 204 at step 12.5k, about ten times $tcrit(24)$, then falls to
176 at step 70k, 14% below the peak. From step 35k the traces still rise by 10
to 14% during the draws, so those values are probably underestimates.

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

== Distance to ridge and dMMSE over training

Method in @distance. Pre-training is measured on $DD^((1))$, fine-tuning on
$DD^((1))_"new"$ (run 2026-12-17 on Modal, CPU only).

#figure(
  image("figures/full-model-distance.png", width: 100%),
  caption: [L2 distance of each checkpoint's predictions to ridge (solid) and to
    memorization, dMMSE#sub[$M$] (dashed), raw (faint) and smoothed, with
    $tcrit(M)$ (the minimum of the smoothed $DD^((infinity))$ loss). Left:
    pre-training on $DD^((1))$, dMMSE over the pre-training tasks. Right:
    fine-tuning on $DD^((1))_"new"$, dMMSE over the new tasks. Compare Carroll
    Fig. 1 (bottom left).],
)

#figure(
  image("figures/full-model-distance-all-tasks.png", width: 100%),
  caption: [As the previous figure, but each run on its own $M$ tasks: left,
    pre-training on $DD^((M))$; right, fine-tuning on $DD^((M))_"new"$ (512
    sequences each, tasks drawn uniformly from the $M$ tasks).],
)

#figure(
  image("figures/full-model-distance-inf.png", width: 100%),
  caption: [As the first distance figure, but both panels on the same
    $DD^((infinity))$. Memorization is dMMSE#sub[$M$] over the pre-training
    tasks (left) and over the new tasks (right).],
)

#figure(
  image("figures/full-model-distance-tcrit.png", width: 100%),
  caption: [Fine-tuning: L2 distance on $DD^((1))_"new"$ from each checkpoint to
    the same $M$'s pre-training checkpoint at $tcrit(M)$, with fine-tuning's
    $tcrit(M)$.],
)

#figure(
  table(
    columns: 7,
    [$M$], [16], [24], [32], [46], [64], [90],
    [Pre-training, closest to ridge ($DD^((1))$)],
    [97],
    [97],
    [85],
    [78],
    [69],
    [68],

    [Pre-training $tcrit(M)$ checkpoint to ridge ($DD^((1))_"new"$)],
    [108],
    [100],
    [90],
    [81],
    [72],
    [75],

    [Fine-tuning, closest to ridge ($DD^((1))_"new"$)],
    [97],
    [96],
    [93],
    [89],
    [83],
    [82],

    [Fine-tuning, closest to the pre-training $tcrit(M)$ checkpoint],
    [128],
    [116],
    [106],
    [101],
    [86],
    [86],
  ),
  caption: [Minima of the smoothed curves (L2 distance).],
)
