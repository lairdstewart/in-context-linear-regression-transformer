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

// Source labels for the tables below.
#let carroll = [Carroll]
#let icl = [icl]

// Values for the 172k model, where they differ from the 2.65M model.
#let alt(x) = text(fill: rgb("#1f6feb"))[(#x)]

// Shared style for the three tables below.
#let spec(columns, header, ..rows) = table(
  columns: columns,
  stroke: none,
  inset: (x: 5pt, y: 3.5pt),
  align: left,
  table.hline(),
  table.header(..header.map(h => [*#h*])),
  table.hline(stroke: 0.5pt),
  ..rows,
  table.hline(),
)

#heading(numbering: none)[Experiment setup]

A task is a latent regression vector $tk in RR^D$. Given a task, a sequence
$x_k tilde q(x) = Nrm(0, I_D)$ and
$y_k tilde q(y | x_k, tk) = Nrm(tk^top x_k, sigma^2)$, This defines $q(S | tk)$.
Combining it with a task distribution $q(tk)$ gives the data distribution
$q(S) = q(S | tk) q(tk)$. A dataset $DD = {S^i}_(i=1)^N$ is drawn by sampling a
task $tk^i tilde q(tk)$ and then a sequence $S^i tilde q(S | tk^i)$,
independently for each $i$.

The task distribution depends on the task diversity $M in NN$. Fix one unbounded
i.i.d. sequence of tasks $TT_M = {tk_1, tk_2, ... tk_M} tilde Nrm(0, I_D)$. For
finite $M$, the task set is $TT_M = {tk_1, ..., tk_M}$ and
$q_M (tk) = "Uniform"(TT_M)$. Write $q_M (S)$ for the resulting data
distribution and $DD^((M))$ for a dataset drawn from it.

The task sets are nested by construction:
$TT_1 subset.eq TT_2 subset.eq dots.c subset.eq TT_infinity$. In particular, the
root task $tk_1$ is in every task set, so all models can be compared on the same
distribution $q(S | tk_1)$.

Following Carroll et al. (App. A.2), each sequence
$S = (x_1, y_1, ..., x_K, y_K)$ is encoded as $2K$ tokens in $RR^(D+1)$: each
input $x_k$ becomes the token $(0, x_k)$ and each label $y_k$ becomes the token
$(y_k, 0, ..., 0)$. The prediction $hat(y)_k$ is the first coordinate of the
model's output at the token for $x_k$ (positions $0, 2, 4, ...$). All other
output coordinates are ignored in both training and evaluation.

todo: define $D(infinity)$

Carroll et al. reuse the model architecture from Hoogland et al. Wherever they
do not specify details about the model or training process (e.g., dropout, Adam
$epsilon$, gradient clipping, and precision) I assume these are taken from
Hoogland et al.'s code.

Carroll share results for three smaller models in App. I of Caroll 2025. I
choose to reproduce results with 172k parameters and 4 heads because it keeps
the number of heads constant and only changes the width as compared to their
primary 2.65M model.

Carroll et al. train 24 values of $M$, from 1 to $2^15$ plus $infinity$. That is
too expensive for me, so I train fewer. So far I only use $M = 64$. todo: pick
the rest of the $M$ values.

I save checkpoints at steps 0 and $T$, every 1000 steps, and at 50 log-spaced
steps per decade (260 in total). That is 363 checkpoints per run. Carroll et al.
save every 100 steps and at 1000 log-spaced steps, 2203 in total. todo: why
sparser.

Unless otherwise specified, all settings use PyTorch defaults (version 2.15).

#figure(
  spec(
    (auto, auto, auto, auto),
    ("Symbol", "Description", "Value", "Source"),
    $D$,
    [Task dimension],
    [8],
    carroll,
    $K$,
    [In-context examples per sequence],
    [16],
    carroll,
    $q(x)$,
    [Input distribution],
    $Nrm(0, I_D)$,
    carroll,
    $sigma^2$,
    [Label noise variance],
    [0.125],
    carroll,
  ),
  caption: [Data.],
)

#figure(
  spec(
    (auto, auto, auto, auto),
    ("Symbol", "Description", [2.65M #alt[172k]], "Source"),
    [],
    [Transformer type],
    [Decoder-only],
    carroll,
    [],
    [LayerNorm placement],
    [Pre-LN],
    carroll,
    [],
    [Positional embedding],
    [Learned],
    carroll,
    [],
    [Positional embedding init.],
    $"Unif"(-1/sqrt(2K), 1/sqrt(2K))$,
    icl,
    $L$,
    [Layers],
    [2],
    carroll,
    $H$,
    [Attention heads],
    [4],
    carroll,
    [],
    [Head dimension ($#demb \/ H$)],
    [128 #alt[32]],
    carroll,
    $#demb$,
    [Residual stream width],
    [512 #alt[128]],
    carroll,
    $#dmlp$,
    [MLP hidden width],
    [512 #alt[128]],
    carroll,
    [],
    [MLP activation],
    [ReLU],
    icl,
    [],
    [Attention mask],
    [Causal],
    icl,
    [],
    [Attention score scaling],
    $1 \/ sqrt(#demb \/ H)$,
    icl,
    [],
    [Bias on $Q, K, V$ projections],
    [None],
    icl,
    [],
    [Bias on token / pos. embeddings],
    [None],
    icl,
    [],
    [Bias on MLP and unembedding],
    [Yes],
    icl,
    [],
    [Attention output projection $W_O$],
    [None],
    [#carroll (derived)],
    [],
    [LayerNorm before unembedding],
    [Yes],
    icl,
    $2K$,
    [Context length (tokens)],
    [32],
    carroll,
    $d$,
    [Parameter count],
    [2.65M #alt[172k]],
    [#carroll (derived)],
  ),
  caption: [Model.],
)

#figure(
  spec(
    (auto, auto, auto, auto),
    ("Symbol", "Description", "Value", "Source"),
    [],
    [Loss],
    [MSE, averaged over all $K$ positions],
    carroll,
    [],
    [Optimizer],
    [Adam],
    carroll,
    $beta_1, beta_2$,
    [Adam decay rates],
    [0.9, 0.999],
    carroll,
    $epsilon$,
    [Adam epsilon],
    $10^(-8)$,
    icl,
    $eta$,
    [Maximum learning rate],
    [0.003],
    carroll,
    [],
    [LR at update $t >= 1$ \ (linear warmup, then constant)],
    $eta_t = eta min(1, t \/ 50"k")$,
    carroll,
    [],
    [Dropout],
    [None],
    icl,
    $lambda_"wd"$,
    [Weight decay],
    [0],
    carroll,
    $#Btr$,
    [Batch size],
    [1024],
    carroll,
    $T$,
    [Training steps],
    [150,000],
    carroll,
    $N$,
    [Training sequences (each used once)],
    [153.6M],
    carroll,
    [],
    [Gradient clipping],
    [None],
    icl,
    [],
    [Precision],
    [fp32],
    icl,
    [],
    [Initialization],
    [PyTorch default, same for all $M$],
    carroll,
  ),
  caption: [Training (same for both models).],
)
