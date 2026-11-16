// Replication spec for Carroll et al. (2025). Compile: typst compile training-details.typ

#set document(title: "Replicating Carroll et al. (2025)")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show link: set text(fill: blue.darken(20%))

// Provenance tags
#let src = text(fill: rgb("#1a7f37"), size: 0.85em)[(source)]
#let guess = text(fill: rgb("#cf222e"), size: 0.85em, weight: "bold")[(guess)]

// Paper notation
#let tk = $bold(t)$
#let TT = $cal(T)$
#let DD = $cal(D)$
#let CC = $cal(C)$
#let MM = $cal(M)$
#let Nrm = $cal(N)$
#let tcrit(m) = $t^"crit"_#m$
#let demb = $d_"embed"$
#let dmlp = $d_"MLP"$
#let Btr = $B_"train"$

#align(center)[
  #text(size: 16pt, weight: "bold")[Replicating Carroll et al. (2025): training and evaluation spec]
]

What you need in order to reproduce the training setup of "Dynamics of
Transient Structure in In-Context Linear Regression Transformers" [1].

Source labels used inline:

- *[C25 x]*: the paper [1], section or appendix x (read from the arXiv v2
  LaTeX source).
- *[T-code: file]*: timaeus-research/icl [2], commit 5baf730, the codebase of
  Hoogland et al. 2024 [3].

Carroll et al. released no code. They do say they use "the same in-context
linear regression transformer architecture as [Hoogland et al. 2024]"
[C25 App. A.1], so T-code is the best evidence for details the paper leaves
out.

Every item is tagged with one of two labels:

- #src: in the paper or T-code, or follows directly from them (e.g. by
  arithmetic on stated numbers).
- #guess: neither source says; we're in the dark.

#outline(depth: 2)

= Notation (as in the paper)

Data:

- $D$: task dimension. $K$: number of in-context examples. $sigma^2$: noise
  variance.
- $tk in RR^D$: a task. $tk_1, tk_2, ...$: the fixed sequence of tasks.
- $TT_M = {tk_1, ..., tk_M}$: the task set for task diversity $M$.
- $q_M (tk)$: the task distribution. $"Uniform"(TT_M)$ for finite $M$,
  $Nrm(0, I_D)$ for $M = infinity$.
- $S = (x_1, y_1, ..., x_K, y_K)$: one sequence.
  $S_(<= k) = (x_1, y_1, ..., x_(k-1), y_(k-1), x_k)$: the context for
  predicting the label $y_k$.
- $q(S | tk)$: sequences for a fixed task. $q_M (S)$: sequences with
  $tk tilde q_M (tk)$.
- $DD^((M))$: a dataset sampled from $q_M (S)$.
- $MM$: the set of task diversities trained on.

Model and training:

- $w$: the transformer's parameters. $w_t^M$ is run $M$'s parameters at
  training step $t$, and $w_*^M$ its fully trained parameters.
- $f(S_(<= k), w)$: the transformer's prediction $hat(y)_k$ for $y_k$.
- $d$: the total parameter count (2.65M). Widths are #demb and #dmlp.
- $L$: layers. $H$: heads per layer.
- $T$: number of training steps. #Btr: training batch size. $eta$: maximum
  learning rate.
- $CC$: the set of checkpoint steps.
- $ell$: loss. $ell_(N,k)$ is the per-token empirical loss and $ell_N$ the
  empirical loss over $N$ sequences. $ell^M_B$ is the loss of run $M$ on a
  $B$-sequence eval set ($ell^infinity_B$ for OOD).
- #tcrit($M$): critical time of run $M$.

Predictors:

- $"dMMSE"_M$ and ridge: the two idealized predictors. Their predictions at
  position $k$ are $g^M_k$ and $g^infinity_k$, with task estimates
  $hat(tk)^M_k$ and $hat(tk)^infinity_k$.

Beware:

- $N$ is the number of training sequences in @training and the number of
  log-spaced checkpoints in @checkpoints.
- $gamma$ is both the SGLD localization strength and the PCA trajectory
  $gamma_M (t)$.
- Raventós et al. and both codebases call the task $w$, not $tk$.

= Data

- $D = 8$, $K = 16$ #src [C25 Sec. 3.1]
- $x_k tilde q(x) = Nrm(0, I_D)$ #src [C25 Sec. 3.1]
- $y_k tilde q(y | x_k, tk) = Nrm(tk^top x_k, sigma^2)$ #src [C25 Sec. 3.1]
- $sigma^2 = 0.125$, so the noise std is $approx 0.354$ #src [C25 Sec. 3.1,
  App. A]

== Nested task sets

Fix one unbounded i.i.d. sequence $tk_1, tk_2, ... tilde Nrm(0, I_D)$. For
finite $M$, $TT_M = {tk_1, ..., tk_M}$ and $q_M (tk) = "Uniform"(TT_M)$, so
the sets are nested: $TT_1 subset.eq TT_2 subset.eq dots.c subset.eq
TT_infinity$. For $M = infinity$, $q_infinity (tk) = Nrm(0, I_D)$, i.e. a
fresh task for every sequence #src [C25 Sec. 3.1].

The root task $tk_1$ is in every $TT_M$. That's what lets all models be
compared on the same data, $q_1(S)$ (@evaluation).

A dataset from $q_M (S)$ is drawn sequence by sequence: each $S^i$ gets its
own task $tk^i tilde q_M (tk)$ (uniform with replacement from $TT_M$), its own
$x$'s and its own noise, all i.i.d. #src [C25 Sec. 3.1].

== Task diversities $MM$ <diversities>

Read off their critical-time table #src [C25 App. B.2]:

$ MM = {1, 2, 4, 6, 8, 16, 24, 32, 46, 64, 90, 128, 182, 256, 362, 512, 724, \
  1024, 2048, 4096, 8192, 16384, 32768, infinity} $

That's $|MM| = 24$ runs: roughly half-octave spacing from 4 to 1024, then
powers of two up to $2^15$.

= Model

A decoder-only, pre-LayerNorm transformer with a learnable positional
embedding, modelled on nanoGPT #src [C25 App. A.1].

- $L = 2$, $H = 4$ (head size 128) #src
- $#demb = 512$, $#dmlp = 512$ (not $4 #demb$) #src
- $d = 2.65"M"$ parameters #src [C25 Sec. 4.1]
- Context length $2K = 32$ tokens #src
- Dropout: none #src [T-code]
- Init: PyTorch defaults, with the same initial parameters $w_0^M$ for every
  $M in MM$ #src [C25 App. A.3]. The positional embedding is a
  $"Linear"(2K -> #demb)$ weight, so it gets PyTorch's Kaiming-uniform init
  #src [T-code].

== Tokenization #src [C25 App. A.2]

The tokenization map $tau$ turns $S$ into $2K$ tokens, each in $RR^(D+1)$:

$ "x-token" = (0, x_k), quad "y-token" = (y_k, 0, ..., 0), $
$ tau(S) = ("x-token"_1, "y-token"_1, ..., "x-token"_K, "y-token"_K). $

The projection $pi_Y$ reads the first coordinate of the outputs at the
x-token positions (0, 2, 4, ...), giving $(hat(y)_1, ..., hat(y)_K)$. The
other output coordinates are not trained or evaluated.

== Layer by layer #src [T-code: regression/dtransformer.py]

```text
h  = Linear(D+1 -> d_embed, bias=False)(tau(S)) + P
     # P: learnable (2K x d_embed) positional embedding
for each of the L blocks:
    h = h + Attn(LayerNorm(h))
        # Q, K, V: Linear(d_embed -> d_embed, bias=False) each,
        # causal mask, scores / sqrt(d_embed / H), softmax;
        # NO output projection W_O
    h = h + MLP(LayerNorm(h))
        # Linear(d_embed -> d_MLP) -> ReLU -> Linear(d_MLP -> d_embed),
        # with biases
out = Linear(d_embed -> D+1, bias=True)(LayerNorm(h))
(y_hat_1, ..., y_hat_K) = pi_Y(out) = out[:, 0::2, 0]
```

Notes:

- *No attention output projection* #src. The paper doesn't mention it; it
  follows from the parameter count. With this architecture and $D = 8$,
  $K = 16$, $#demb = #dmlp = 512$, $L = 2$:
  - without $W_O$: $d =$ 2,654,217, which matches "2.65 million"
  - with $W_O$: $d =$ 3,178,505

  The same counting reproduces Hoogland et al.’s "\~50k"-parameter model
  (52,741, which does include $W_O$). T-code exposes this as `include_output`.
- The ReLU MLP and the final LayerNorm before the unembedding come from
  T-code; the paper states neither #src [T-code].

= Training #src [C25 App. A.3] <training>

Objective: the empirical loss, i.e. MSE averaged over all $K$ positions and
the sequences in the batch [C25 Sec. 3.2, eq. 2-3]:

$ ell_N (w) = 1/K sum_(k=1)^K ell_(N,k)(w), quad
  ell_(N,k)(w) = 1/N sum_(i=1)^N (f(S^i_(<= k), w) - y^i_k)^2 $

- Optimizer: Adam, $beta_1, beta_2 = 0.9, 0.999$ #src. Adam's $epsilon$:
  $10^(-8)$ (T-code doesn't set it, so it's the PyTorch default) #src [T-code]
- $eta = 0.003$ #src
- LR schedule: linear from 0 to $eta$ over steps 0--50k, then constant to the
  end (no decay) #src. The paper's table calls this "increase then constant",
  with the increase taking 33.3% of training.
- $lambda_"wd" = 0$ (no explicit regularization of any kind) #src
- $#Btr = 1024$, $T =$ 150,000 (the same for every $M$), so
  $N =$ 153,600,000 training sequences #src. Since $N = #Btr dot T$ exactly,
  training is a single pass: each step uses #Btr new sequences and none is
  reused.
- Seed: 1 #src
- Gradient clipping: none #src [T-code]
- Precision: fp32 #src [T-code sets no dtype or autocast]
- Compute: 3--4 TPU-hours per run #src

Notes:

- Training on every position, not only the last, is "an important design
  choice for our results" #src [C25 App. A.2].
- All runs converged except $M = 182$ and $256$, whose loss was still
  decreasing slowly at step $T$ #src.

= Checkpoints #src [C25 App. A.4] <checkpoints>

$CC = CC_"linear" union CC_"log"$, with $T = 150"k"$ and $N = 1000$:

$ CC_"linear" = {0, 100, 200, ..., T}, quad
  CC_"log" = {floor(T^(j\/(N-1))) : j = 0, 1, ..., N-1}, quad
  |CC| = 2203 $

That's $|CC| dot |MM| = 2203 dot 24$ checkpoints; at about 10.6 MB of fp32
parameters each, about 560 GB in total.

= Evaluation #src [C25 App. B, Sec. 4] <evaluation>

Three fixed eval datasets, each of $B = 512$ sequences sampled independently
of training:

- $DD^((1)) tilde q_1(S)$: root task $tk_1$ only. Defines the feature space
  for the joint trajectory PCA. Loss $ell^1_B$.
- $DD^((M)) tilde q_M (S)$: run $M$'s own training distribution.
  In-distribution loss $ell^M_B$.
- $DD^((infinity)) tilde q_infinity (S)$: Gaussian tasks. Out-of-distribution
  (OOD) loss $ell^infinity_B$.

*Critical time* #tcrit($M$) $in CC$: the step that minimizes
$ell^infinity_B (f_M)$, computed after Gaussian smoothing of the loss curve
(std 20, in units of checkpoints) #src [C25 App. B.2, App. D]. Use their
table as a check: #tcrit($64$) $= 9.2"k"$ and #tcrit($512$) $= 34.4"k"$,
while for $M >= 1024$ it is close to the end of training.

*Idealized predictors*, used both for loss comparison and for projection into
the PCA space #src [C25 Sec. 3.3]:

- dMMSE: $g^M_k (S_(<= k)) = (hat(tk)^M_k)^top x_k$, where $hat(tk)^M_k$ is a
  weighted average of the tasks $tk_m in TT_M$ with weights
  $ "weight"(tk_m) prop exp(-1/(2 sigma^2) sum_(j=1)^(k-1) (y_j - tk_m^top x_j)^2). $
  At $k = 1$ the sum is empty, so $hat(tk)^M_1$ is the plain mean of $TT_M$.
- ridge: $g^infinity_k (S_(<= k)) = (hat(tk)^infinity_k)^top x_k$, with
  $hat(tk)^infinity_1 = 0$ and, for $k > 1$,
  $ hat(tk)^infinity_k = (X^top X + sigma^2 I_D)^(-1) X^top Y, $
  where $X = (x_1^top, ..., x_(k-1)^top)$ and $Y = (y_1, ..., y_(k-1))$.

== Joint trajectory PCA #src [C25 Sec. 4.2, App. C]

+ For each checkpoint $w_t^M$, run the model on $DD^((1))$ and concatenate all
  the predictions into one row vector $f(DD^((1)), w_t^M) in RR^(B K)$, where
  $B K = 512 dot 16 = 8192$.
+ Stack the rows for $t in CC$ into $F_M in RR^(|CC| times B K)$, then stack
  the $F_M$ for all $M in MM$ into $F_MM in RR^(|MM||CC| times B K)$
  (52,872 $times$ 8192).
+ Mean-center $F_MM$ and take its SVD, $F_MM = U Lambda V^top$. The first $v$
  columns of $V$ form the loading matrix $V_v$; their span is the "essential
  subspace". The main figures use $v = 2$ (27.5% explained variance); App. C
  uses $v = 4$.
+ Project with $pi_v (y) = y V_v$. Run $M$'s trajectory is the curve
  $gamma_M (t) = pi_v (f(DD^((1)), w_t^M))$, and its $i$-th coordinate
  $gamma^i_M$ is a "PC-over-time curve". Smooth these with the same Gaussian
  (std 20).
+ Encode each predictor the same way, as the row vector $G_M$ of its
  predictions on $DD^((1))$, and project it to the point $pi_v (G_M)$. The
  $G_M$ are *not* included in $F_MM$ when fitting the PCA.
+ Results are reported as stable for $B >= 16$ [C25 App. C.5].

== LLC estimation #src [C25 Sec. 5, App. F]

Only needed for Sec. 5 of the paper. The local learning coefficient (LLC)
$lambda$ [4] at $w_*^M$ is estimated as

$ hat(lambda)(w_*^M) = n beta (EE^beta_(w | w_*^M, gamma) [ell_n (w)]
  - ell_n (w_*^M)), $

where the expectation is over the localized Gibbs posterior

$ p(w; w_*^M, beta, gamma) prop
  exp(-n beta ell_n (w) - gamma/2 norm(w - w_*^M)^2). $

It is sampled with SGLD:

- $C = 8$ chains
- 4000 steps per chain: $T_"burn-in" = 2500$ burn-in steps, then
  $T_"SGLD" = 1500$ draws
- step size $epsilon = 5 times 10^(-5)$
- localization strength $gamma = 0.01$
- $n beta = 30$
- SGLD minibatch size $m = 1024$

Calibrate by sweeping $epsilon$ and $n beta$ and looking for a range where
$hat(lambda)$ doesn't depend on $epsilon$ [5]. Check convergence with the
Geweke, Gelman-Rubin and relative-percentage-difference diagnostics. Cost:
about 1 TPU-hour per run.

= Guesses

Things neither the paper nor T-code pins down:

- Whether Carroll et al.’s code matches T-code at all where the paper is
  silent (MLP activation, final LayerNorm, no dropout, Adam $epsilon$, no
  clipping, fp32). The paper only says the _architecture_ is the same as
  Hoogland et al.’s #guess
- Training hyperparameters for the smaller App. I architectures. Suggested:
  assume unchanged #guess

= Architecture variants (optional) #src [C25 App. I]

All have $L = 2$ and $#demb = #dmlp$. Parameter counts $d$ are computed with
the same counting as above, assuming no $W_O$ #src:

- $H = 1$, $#demb = #dmlp = 128$: $d approx 172"k"$
- $H = 4$, $#demb = #dmlp = 128$: $d approx 172"k"$ ($H$ doesn't change $d$)
- $H = 4$, $#demb = #dmlp = 256$: $d approx 672"k"$
- (primary) $H = 4$, $#demb = #dmlp = 512$: $d = 2.65"M"$

Smaller models show slightly lower task diversity thresholds but behave
qualitatively the same, so they could be a cheaper starting point.

#heading(numbering: none)[Bibliography]

[1] L. Carroll, J. Hoogland, M. Farrugia-Roberts, D. Murfet. "Dynamics of
Transient Structure in In-Context Linear Regression Transformers." 2025.
arXiv:2501.17745 (v2). #link("https://arxiv.org/abs/2501.17745")

[2] Timaeus Research. icl (code for [3]), branch main, commit 5baf7302,
2 Oct 2024. #link("https://github.com/timaeus-research/icl")

[3] J. Hoogland, G. Wang, M. Farrugia-Roberts, L. Carroll, S. Wei,
D. Murfet. "The Developmental Landscape of In-Context Learning." 2024.
arXiv:2402.02364. #link("https://arxiv.org/abs/2402.02364")

[4] E. Lau, Z. Furman, G. Wang, D. Murfet, S. Wei. "The Local Learning
Coefficient: A Singularity-Aware Complexity Measure." AISTATS 2025.
arXiv:2308.12108.

[5] A. K. Xu. "Hyperparameter Tuning for Local Learning Coefficient
Estimation." Master's thesis, University of Melbourne, 2024.

[6] A. Raventós, M. Paul, F. Chen, S. Ganguli. "Pretraining task diversity
and the emergence of non-Bayesian in-context learning for regression."
NeurIPS 2023. arXiv:2306.15063. (Origin of the setup; Carroll's Sec. 3
follows it.)

#pagebreak()
#heading(numbering: none)[Appendix: training setup]

Values the paper leaves unstated (dropout, Adam $epsilon$, gradient clipping,
precision) are taken from the public code of Hoogland et al. [3], whose
architecture Carroll et al. state they reuse.

#let group(name) = table.cell(colspan: 3, inset: (x: 5pt, top: 7pt, bottom: 3.5pt))[_#name _]

#figure(
  table(
    columns: (auto, 1fr, auto),
    stroke: none,
    inset: (x: 5pt, y: 3.5pt),
    align: (left, left, left),
    table.hline(),
    table.header([*Symbol*], [*Description*], [*Value*]),
    table.hline(stroke: 0.5pt),

    group[Data],
    $D$, [Task dimension], [8],
    $K$, [In-context examples per sequence], [16],
    $q(x)$, [Input distribution], $Nrm(0, I_D)$,
    $sigma^2$, [Label noise variance], [0.125],
    $q_M (tk)$, [Task distribution: uniform over the first $M$ tasks of one
      fixed i.i.d. sequence], $"Uniform"(TT_M)$,

    group[Model],
    [], [Architecture], [Pre-LN decoder-only transformer, \ learned positional embedding],
    $L$, [Layers], [2],
    $H$, [Attention heads], [4],
    $#demb$, [Residual stream width], [512],
    $#dmlp$, [MLP hidden width], [512],
    $2K$, [Context length (tokens)], [32],
    $d$, [Parameter count], [2.65M],
    [], [Dropout], [None],
    [], [Initialization], [PyTorch default, same for all $M$],

    group[Training],
    [], [Loss], [MSE, averaged over all $K$ positions],
    [], [Optimizer], [Adam],
    $beta_1, beta_2$, [Adam decay rates], [0.9, 0.999],
    $epsilon$, [Adam epsilon], $10^(-8)$,
    $eta$, [Maximum learning rate], [0.003],
    [], [Learning-rate schedule], [Linear warmup over 50k steps, \ then constant],
    $lambda_"wd"$, [Weight decay], [0],
    $#Btr$, [Batch size], [1024],
    $T$, [Training steps], [150,000],
    $N$, [Training sequences (each used once)], [153.6M],
    [], [Gradient clipping], [None],
    [], [Precision], [fp32],
    [], [Seed], [1],
    table.hline(),
  ),
  caption: [Training setup, following Carroll et al. [1].],
)
