#import "defs.typ": *

= Model and training

Carroll et al. reuse the model architecture from Hoogland et al. Wherever they
do not specify details about the model or training process (e.g., dropout, Adam
$epsilon$, gradient clipping, and precision) I assume these are taken from
Hoogland et al.'s code.

Carroll share results for three smaller models in App. I of Caroll 2025. I
choose to reproduce results with 172k parameters and 4 heads because it keeps
the number of heads constant and only changes the width as compared to their
primary 2.65M model.

Unless otherwise specified, all settings use PyTorch defaults (version 2.15).

In the Source columns below, "Carroll" is Carroll et al. 2025 and "icl" is
Hoogland et al.'s code, #link(
  "https://github.com/timaeus-research/icl",
)[`timaeus-research/icl`] (commit `5baf730`), from Hoogland et al. 2024, "The
Developmental Landscape of In-Context Learning" (#link(
  "https://arxiv.org/abs/2402.02364",
)[arXiv:2402.02364]).

== Architecture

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

== Training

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
    [LR at update $t >= 1$ \ (linear from 0, then constant)],
    $eta_t = eta min(1, (t - 1) \/ (50"k" - 1))$,
    [#carroll, #icl (indexing)],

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

Learning-rate schedule: Carroll A.3 says the learning rate "increases linearly
from 0 to 0.003 over the first 50k steps and remains constant thereafter" but
not which update gets which value. I follow icl's indexing: icl steps a PyTorch
scheduler after each update, so update $t$ uses the value after $t - 1$
scheduler steps, and its warmup reaches the peak after $"warmup" - 1$ steps. So
update 1 has learning rate 0 and update 50,000 is the first at 0.003. icl's own
schedule (`OneCycleLR`, 50% warmup, then linear decay) differs from Carroll's
and is not used.
