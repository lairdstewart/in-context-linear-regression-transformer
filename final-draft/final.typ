/*
You need to conduct a research project on machine learning. You may work
individually or in pairs. All parts of the project are submitted by email to the
instructor. This course is intended to prepare you for Ph.D.-level research in
machine learning. Consequently, in terms of both scope and quality, your project
should be appropriate for a strong conference in machine learning. Your project
should engage with machine learning topics at methodological or low level (i.e.,
it should do more than "just call APIs")

The project report will be due on December 14, and is worth 25% of the final
grade. Please summarize all your findings (empirical, algorithmic, theoretical)
in a scientific report. We expect there is an introduction section, a background
section, a main result section, and a conclusion section. Depending on your
project, you may include an experimental section and/or discussion section.
Please always give proper citations to prior work or results. Be precise and
concise. We expect the report to be at most 8 pages (excluding references).
*/

#import "../docs/defs.typ": *
#import "@preview/bloated-neurips:0.8.0": appendix, neurips2026

#let affls = (
  nyu: (institution: "NYU"),
)
#let tcrit(m) = $t^"crit"_#m$

#let authors = (
  (name: "Laird Stewart", affl: "nyu", email: "lairdstewart@nyu.edu"),
)

#show: neurips2026.with(
  title: [
    Developmental interpretability of in-context linear regression transformers
    under shifted task distribution
  ],
  authors: (authors, affls),
  abstract: [
    I ask how development of the internal structure of in-context linear
    regression transformers varies under a shift in training data distribution
    resembling supervised fine-tuning. I first summarize Hoogland et al.'s
    in-context linear regression transformer and my "fine-tuning" extension. I
    then analyze the transformer's development via loss and L2 distance between
    model outputs and those of idealized regression and memorization algorithms.
    Finally, I introduce the local learning coefficient and explore it as an
    unsupervised alternative to the L2 distance metric. I find that during
    "fine-tuning" the model undergoes a similar temporary transition past the
    idealized regression algorithm. Further, the LLC trajectory over model
    training checkpoints does not reveal the ridge phenomenon.

    _Under high-level guidance I used AI to implement all code and run the
    training and analysis on rented GPUs. The experimental design, analysis
    decisions, and written report are my own._
  ],
  bibliography: bibliography("refs.bib"),
  accepted: none,
  aux: (font: (family: ("Times New Roman",))),
)

// Let figures float to the top or bottom of a page so text fills the gaps.
#set figure(placement: auto)

// Color URL links blue (citations and cross-references stay black).
#show link: it => if type(it.dest) == str { text(fill: blue, it) } else { it }

= Introduction

Some argue that understanding the relationship between the data distribution,
loss landscape, and algorithmic structures in the learned model is central to AI
alignment@lehalleur2025. A robust understanding of learning dynamics would allow
developers to identify key structural changes in the algorithmic structures
within the learned model (e.g., grokking) during training. This may enable the
prediction and understanding of the emergence of dangerous capabilities. A
theory of learning dynamics may also help analyze (historically non-robust
@siddiqui2026) LLM unlearning techniques by identifying the "inverse" of these
developmental structural shifts to understand what has been unlearned.

In-context linear regression transformers offer a testbed to explore these
questions. These models operate on a dictionary of real numbers and learn to
predict, in-context, sequences of ${x,y}$ pairs drawn from a linear model with
Gaussian noise. Ownership of the data-generation process and ex-ante knowledge
of the optimal algorithms allow us to causally intervene on and investigate
internal model development.

= Setup

== In-context Linear Regression Transformers

The following is a summarization of Carroll et al.'s in-context linear
regression transformer setting. See @carroll2025[Sec. 3] for more details.

A sequence of ${bold(x),y}$ pairs, $S=(bold(x)_1, y_1, dots,
  bold(x)_16,y_16)in (RR^8 times RR)^16$, is generated in three stages. First, a
single latent task $bold(t)in RR^8$ is drawn uniformly from a collection
$cal(T)_M={bold(t)_1,bold(t)_2, dots bold(t)_M}$ where $M$ is the task diversity
and $bold(t)_i tilde cal(N)(0, I_8)$. Second, 16 values of $bold(x)$ are sampled
from $cal(N)(0, I_8)$. Third, 16 corresponding $y$ values are sampled from
$cal(N)(bold(t)^top bold(x)_k, 0.125)$. The model is trained on a dataset with a
fixed task diversity collection $cal(T)_M$ and sequences are generated
independently.

/*
To simplify later analysis, these
collection of tasks are nested by construction, $cal(T)_1subset.eq cal(T)_2,
subset.eq cal(T)_3, dots$. */

Before feeding our $bold(x) in RR^8$ and $y in RR$ into to the model, we pad
them into a 9-dimensional vector with zeroes: $[0, x]$ and $[y, 0 dots 0]$. The
model's output shares this same format, and the corresponding $bold(x)$ and $y$
values are extracted. The model uses learned, absolute positional embeddings.
Details about the model architecture can be found in Appendix A.

Given a dataset ${S^i}_(i=1)^N$, to calculate the empirical loss, define
$S_(lt.eq k)^i eq.delta (bold(x)^i_1, y^i_1, dots bold(x)^i_(k-1),y^i_(k-1),bold(x)^i_k)$
and average the squared error between each $y_i$ across the dataset:

$
  ell_N (f)=1/N 1/K sum_(i=1)^N sum_(j=1)^K (f(S^i_(lt.eq j))-y^i_j)^2
$ <loss>

where $f()$ is the transformer's extracted value of $y$. During training a model
with task diversity $M$, each batch consists of 512 sequences. Each sequence has
a single task drawn from $cal(T)_M$ and 16 inputs $x~cal(N)(0, I_8)$.

Empirically, we find the networks settle into one of two learned algorithms:
memorization and ridge regression. In the former, the network memorizes the
collection of tasks $cal(T)_M={bold(t)_1, bold(t)_2, dots, bold(t)_M}$ which
were used to generate the training set and at inference time, learns an
algorithm to find the task which best explains a sub-sequence $S_(lt.eq k)$:

$
  hat(bold(t))^M_k=(sum_(m=1)^M exp(
    -1/(2sigma^2) sum_(j=1)^(k-1)(y_j-bold(t)^top_m
      x_j)^2
  ) bold(t)_m
  )/(sum_(m=1)^M exp(
    -1/(2sigma^2) sum_(j=1)^(k-1)(y_j-bold(t)^top_m
      x_j)^2
  )
  )
$<memorization>

It then predicts $y_k=bold(t)^top x_k$ using that task. In the latter, the
network does not memorize anything from the training-set, it only learns to
perform ridge regression on the sub-sequence $S_(lt.eq k)$ to estimate the task.

$
  hat(bold(t))^infinity_k=(X^top X+sigma^2 I_D)^(-1)X^top Y, quad X=(x_1^top, dots,
    x_(k-1)^top), Y=(y_1, dots, y_(k-1))
$<ridge>


More details can be found in @carroll2025[Sec. 3]. They aren't of great
importance here, but I'll point out two broad ideas:

First, because the memorization technique sees many sequences drawn from a given
task $bold(t)_i$ during training, it can make a lower-variance estimate of
$bold(t)_i$ than the ridge regression method can do with only 15 samples
in-context. Therefore, for finite task diversity, with a large enough network,
the memorization technique will have lower loss than the ridge method.

Second, for a task diversity $M=1$, the memorization technique needs no estimate
of $bold(t)$ in context and directly uses the single memorized task in its
prediction. This is a "simpler" algorithm than ridge regression. At the other
extreme, with $M=1000$, memorizing one thousand latent task vectors seems more
"complex" than learning ridge-regression in context. Therefore, we should expect
that for low task diversity (at the very least, $M=1$) the memorization
technique is simpler, but at some intermediate task-diversity threshold, ridge
will become simpler.


== Research question and motivation

Over the course of training, Raventós et al. @raventos2023 show that models
trained on an intermediate task diversity will initially implement ridge
regression before transitioning into the memorization.

For the project of developmental interpretability to succeed, it must extend
beyond pre-training to to fine tuning and post-training. The first part of this
paper explores how the in-context regression testbed can be used to investigate
learning dynamics during structured fine tuning. In particular, if we "fine
tune" a model by training it on a new collection of tasks $cal(T)_M'$, does the
model temporarily revert back to ridge-regression? If so, how quickly compared
to pre-training?

The second part of this paper applies the Local Learning Coefficient (LLC) to
developmental analysis of the model. Carroll et al. use the LLC to evaluate the
model at the end of, but not during, training. While it's mathematically
imprecise to do so, some have found it qualitatively useful in making
categorizing the development of language models @wang2024.

= Developmental Interpretability of "Fine-tuning"

== Loss

Another benefit of owning the data distribution, is that we can directly access
the "generalization" loss: in this case, performance on tasks $bold(t)_i$ not
present in the training collection $cal(T)_M$. To estimate this loss, define
$D^((infinity))eq.delta {S^i}_(i=1)^N$ where each sequence is generated using an
i.i.d. task $bold(t) ~ cal(N)(0, I_D)$ (the $infinity$ here suggests an infinite
task diversity). We then reuse @loss as the estimator for the generalization
loss.


#figure(
  image("../docs/figures/full-model-finetune-dinf.png", width: 100%),
  caption: [Generalization loss on $D^((infinity))$ vs. training step.
    Pre-training (left) and fine-tuning (right). Circles mark the minimum (to be
    used for reference in other plots). Grey dashed line marks the loss had the
    model always predicted $0$. This line depends on the empirical dataset and
    its expected value is 8.125 (see Appendix @d-inf). The loss curves start
    above the dotted line because the model initially predicts randomly which is
    punished by the loss:
    $E[(y-hat(y))^2]=E[y^2]+E[hat(y)^2]-2E[y hat(y)]approx 8.125 + E[hat(y)^2]$
    (assuming $y$ and $hat(y)$ are initially uncorrelated, the last term is
    roughly 0)
  ],
) <side-by-side-loss>

@side-by-side-loss shows the $D^(infinity)$ loss at each checkpoint during
training and "fine-tuning". Each colored trajectory corresponds to a separate
model trained with a unique task diversity. The left panel matches Carroll et
al.'s findings@carroll2025. The point of minimum loss of each curve corresponds
to their most "ridge like" internal state. Intermediate task diversities which
exhibit this "transient ridge" phenomenon were chosen intentionally. The right
panel shows the same loss during fine-tuning (note the x-axis' log scale
resets). Three results emerge. First, each model does revert temporarily to a
more general ridge-like solution. Second, this happens slightly sooner than
during pre-training. Third, the generalization loss of the models with higher
task distribution winds up lower after fine-tuning.

#figure(
  image("../docs/figures/full-model-finetune-losses.png", width: 100%),
  caption: [Fine-tuning: smoothed $DD^((infinity))$ loss and $DD^((M))$ loss on
    the original and the new tasks. Dashed, same colors: loss of predicting 0 on
    each set.],
)<other-m-loss>

@other-m-loss shows the generalization loss, training loss, and the empirical
loss on the previous $M$ tasks during fine-tuning. Again, the models trained
with higher task diversity wind up with lower generalization loss at the end of
fine-tuning (look at the blue curve's starting and finishing position in the
$M=64$ and $M=90$ plots). We observe catastrophic forgetting on the pre-training
tasks for $M={16, 24, 32, 46}$. The models with larger task diversity maintain
some generalization performance.

== L2 Distance

@side-by-side-loss suggests the models temporarily implement a general
algorithm. In fact, because ridge regression is the Bayes optimal posterior, the
final $D^((infinity))$ loss is a measure of how "close" the model is to
implementing ridge regression. We can take this idea a step further by directly
measuring the distance between the model's output and the theoretical ridge or
memorization outputs. To do so, for each batch of training data, construct a
vector of the model's predicted outputs
$(y_1^1, y_2^1, dots y_(16)^1, y_1^2, y_2^2, dots y_(15)^512, y_(16)^512) in
RR^(N K)$ and compare it to the predictions which the theoretical ridge @ridge
or memorization @memorization algorithms would produce using an L2 norm.

#figure(
  image("../docs/figures/full-model-distance-all-tasks-plain.png", width: 100%),
  caption: [L2 distance of each checkpoint's predictions to ridge (solid) and to
    memorization (dashed). Smoothed over raw values (faint). Left: pre-training.
    Right: fine-tuning. Note that the curves are discontinuous because the
    training distribution shifts, changing the output vectors under comparison.
  ],
)<l2-distance>

@l2-distance shows these L2 distances over the course of training. As expected,
the transient ridge phenomenon appears as a non-monotonic trajectory and the
memorization L2 trajectory terminates at its minimum. Notably, the ridge minimum
L2 norm is not as small during fine-tuning as it is during training.

== Local Learning Coefficient

A third way to analyze the development of the model's internal structure is via
its complexity. Although our model is not trained via Bayesian inference,
stochastic gradient descent (SGD) follows a qualitatively similar tradeoff to
Bayesian internal model selection @chen2023. In other words, SGD favors regions
of high Bayesian posterior probability. The Bayesian marginal likelihood, $Z_n$,
is used in model selection @mackay2003[Ch. 28] and can be used to compare
regions of posterior probability:
$
  Z_n (cal(U))=integral_cal(U) exp(-n ell_n (w)) phi(w) d w
$

where $cal(U)$ is a subset of the network parameter space, $W$, $phi(w)$ is a
prior probability on the weights and $ell_n (w)$ is the average negative log
likelihood. Lau et al. show that:@lau2024

$
  -log Z_n (cal(U)) = ell_n (u^*) n + lambda(u^*) log n + cal(O)_p (log log
    n)
$

where $u^*$ is a global minimum in $cal(U)$ and $lambda(dot)$ is the Local
Learning Coefficient. The first and second terms of this equation represent an
accuracy-complexity tradeoff with $lambda(dot)$ serving as a measure of
complexity. For more details and a geometric motivation of the LLC, see
@llc[Appendix].

The LLC measures the local degeneracy or "flatness" around the minimum $u^*$. It
is estimated as the difference between the loss at the minimum $L(u^*)$ and the
loss at a sequence of samples ${u_1, u_2, ... u_T}$ generated by Stochastic
Gradient Langevin Dynamics (SGLD) over the Gibbs Posterior:@lau2024

$
  hat(lambda)(u^*) = n beta^*[1/T sum_(t=1)^top L_n (u_t) - L_n (u^*)],\
  p(u; u^*, beta, gamma) prop exp lr({ -n beta ell_n (u) - gamma / 2 norm(u - u^*)_2^2 })
$

Where $beta$, $gamma$, and $T$ are hyperparameters. @llc-fig plots the LLC at
each checkpoint during training. Note that the parameter vectors during the SGD
training process aren't necessary local minima, so the LLC is approximate. The
plots reveal no information about the transition between an internal ridge and
memorization solution (recall the model is most ridge-like point at the vertical
line and memorizes at the end).

#figure(
  image("../docs/figures/llc-pretrain-finetune-M24.png", width: 100%),
  caption: [LLC over pre-training (left) and fine-tuning (right) for $M = 24$.
    Error bars: standard deviation over the SGLD chains. The vertical line
    indicates the point of minimum generalization error. The plots curves are
    discontinuous because the calculation of $ell_n (w)$ depends on the training
    distribution which shifts],
)<llc-fig>

= Conclusion

I reproduce Carroll et al.'s results of the "transient ridge" phenomenon
observed in in-context linear regression transformers. I find under a shift of
training distribution resembling fine-tuning, the networks undergo a second
"transient ridge" phase albeit slightly sooner and slightly less robustly.
Further, I find that the LLC trajectory over model training checkpoints does not
reveal the ridge phenomenon.

To aid developmental interpretability, the LLC leaves much to be desired.
Although it can can refined in various ways (cf @wang2024) a scalar will
struggle to describe the complexity in development of a model's internals. Other
developments or artifacts from Singular Learning Theory may still be useful.

#show: appendix

// Keep appendix figures in place instead of floating.
#set figure(placement: none)

= Architecture & Training

Carroll et al.'s @carroll2025 model is based on Hoogland et al.'s @hoogland2024.
To reproduce Carroll's model faithfully, I refer to Carroll's appendix
@carroll2025[Appendix A]. Where details are left unspecified (e.g., dropout,
Adam $epsilon$, gradient clipping, and precision), I fall back to Hoogland and
their codebase (#link(
  "https://github.com/timaeus-research/icl",
)[`github.com/timaeus-research/icl`] commit `5baf730`).

== Architecture

#figure(
  spec(
    (auto, auto, auto, auto),
    ("Symbol", "Description", [2.65M], "Source"),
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
    [128],
    carroll,
    $#demb$,
    [Residual stream width],
    [512],
    carroll,
    $#dmlp$,
    [MLP hidden width],
    [512],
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
    [2.65M],
    [#carroll (derived)],
  ),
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
    [Learning Rate],
    $eta_t = eta min(1, (t - 1) \/ (50"k" - 1))$,
    [#carroll],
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
)

= Code

Full codebase is available on Github (#link(
  "https://github.com/lairdstewart/in-context-linear-regression-transformer/",
)[link])

= $D^((infinity))$ loss from always predicting 0<d-inf>

The label $y$ is drawn from $cal(N)(bold(t)^top bold(x), 0.125)$. The
$D^((infinity))$ loss is the expected average squared error over the $K$
positions of a sequence:

$ L_infinity = E[1/K sum_(k=1)^K (hat(y)_k - y_k)^2] = E[y^2] $

If the model always predicts $hat(y)_k = 0$ and because the $y_k$ does not
depend on its location in the sequence, the inner average does not change the
expectation. Using the equality $"Var"[y]=E[y^2]-mu^2$, we have

$ L_infinity = E[y^2] = sigma^2 + mu^2 = 0.125 + E[(bold(t)^top bold(x))^2] $

Tasks $bold(t)$ and inputs $bold(x)$ are independently drawn from
$cal(N)(0, I_8)$, so $E[bold(t)^top bold(x)]=0$

$
  E[(bold(t)^top bold(x))^2] = E[(sum_i bold(t)_i bold(x)_i)^2] = E[sum_(i,j) bold(t)_i bold(x)_i bold(t)_j bold(x)_j] = sum_(i,j) E[bold(t)_i bold(t)_j] E[bold(x)_i bold(x)_j]
$

In the last step the expectation can be split apart because $bold(x)$ and
$bold(t)$ are independent. Note that
$E[bold(t)_i bold(t)_j] = E[bold(x)_i bold(x)_j] = 0$
when $i eq.not j$, but when $i=j$ we have $E[w^2]=sigma^2+mu^2=1+0$ where $w$
could be imagined as a single entry in $bold(x)$ or $bold(t)$. Therefore the
overall squared inner product is
$ E[(bold(t)^top bold(x))^2] = sum_(i=1)^8 1 = 8 $

Therefore $L_infinity = 8.125$

= Motivation of the LLC<llc>

The engineering of neural networks is frequentest: gradient descent finds a
single parameter vector to be used at inference time. Constructing a Bayesian
posterior distribution over weights is impractical because it would require
sampling from many passes of gradient descent. However, we can still analyze our
models in a Bayesian framework. The Local Learning Coefficient (LLC) is a value
which appears in these analyses and is the central focus of Singular Learning
Theory (SLT).

Consider the Bayesian posterior distribution of the network parameters:
$p(w|D, H)=p(D|w, H)p(w|H)\/ p(D|H)$ where $D$ is our dataset and $H$ is our
model (i.e., network architecture). The evidence, $P(D|H)$ can be viewed as a
description of the accuracy/complexity tradeoff of a given model and is used in
model comparison. For two models with equal loss, models with larger evidence
are "simpler" and preferred in Bayesian model selection @mackay2003.

todo: internal model comparison

For a fixed model, $H$, we can calculate the empirical evidence by marginalizing
across the weights: $p(D_n)=integral_W p(D_n|w)p(w) d w$. Given that
$P(D_n|w)=product_(i=1)^n p(y_i|x_i,w)$ we can write the evidence using the
negative log likelihood:
$L_n (w) = -1/n sum_(i=1)^n log p(y_i|x_i, w)$.#footnote[Notice now, we are
  working with the empirical dataset $D_n$ and I'm assuming $D_n$ is the
  conditional data distribution $product p(y|x)$ rather than $product p(y,x)$.
  The extra conditional $p(x)$ term would cancel out in the numerator and
  denominator in Bayes rule and is traditionally left out.] And, for reasons
that will become clear later, substitute $Delta(w):=L_n (w) -
L_n (w^((0)))$ where $w^((0))$ is the global minimum of the loss:

$
  p(D)=integral_W e^(-n L_n (w))p(w) d w = e^(-n L_n (w^((0))))integral_W e^(-n Delta(w))p(w) d w
$

$Delta(w)$ is the "excess loss" of a set of parameters. Notice that when when
$Delta(w)$ is near $0$, the integrand is 1, and when $Delta(w)$ is large, the
integrand is 0. Assuming this volume is small enough that the prior $p(w)$ is
constant over it, we can write the evidence as:
$
  p(D)approx e^(-n L_n (w^((0))))p(w^((0)))integral_({w: Delta(w) < 1/n}) d w
$

The integral is approximately the volume of weights which are
near-optimal#footnote[This is Laplace's method of approximating integrals of the
  form $integral_a^b e^(M f(x))$ @wikipedia-laplace]. To approximate this
volume, we can take a Taylor expansion of $L_n (w)$ around $w^((0))$, and
substitute it in to $Delta(w)$. The 0th order term, $L_n (w^((0)))$ cancels out
with the $-L_n (w^((0)))$ from $Delta(w)$ and the first order term is 0 since,
by assumption, $w^((0))$ is a local minimum. Drop the 3rd order and higher
terms:

$
  Delta(w) = L_n (w) - L_n (w^((0))) approx 1/2 (w-w^((0)))^top J(w^((0))) (w-w^((0)))
$

Imagine $w$ is a scalar and $w^((0))$ is zero: $Delta(w)=a w^2$ where $a$ is a
constant. The "volume" (i.e., length) where $Delta(w)<1/n$ is
$2/sqrt(a n)prop n^(-1/2)$. Each additional dimension will multiply these
lengths together, so the overall volume will be proportional to $n^(-d/2)$.
Zooming back out, this shows that the evidence, up to a constant, is
approximately $e^(-n L_n (w^((0)))) times n^(-d/2)$.#footnote[If you're familiar
  with the Bayesian Information Criterion (BIC) this should look familiar
  because the BIC is the negative log of the evidence in the limit of
  $n arrow infinity$ and it is $"BIC"=n L_n (w^((0))) + d/2 log n$.] This
justifies why, all else equal, a simpler model with fewer parameters will have a
larger evidence. In this case, d/2 describes our model's complexity.

This approximation assumed that the Hessian, $J$, of our log loss function was
not singular. If it were singular, we could not justify multiplying the
$n^(-1/2)$ lengths together. The Hessian of neural network's loss functions _is
singular_, so the number of parameters, $d$ should not be used to describe the
complexity of the model. SLT shows that this $d/2$ measure of complexity should
be replaced by the learning coefficient, $lambda(w^((0)))$ @watanabe2009. The
learning coefficient has the same interpretation as $d/2$ as well: it is the
exponent which describes the volume of the set of near-optimal parameters:

$
  B(w^((0)), epsilon)={w | L(w)-L(w^((0)))<epsilon}, quad "Vol"(B(w^((0)),
      epsilon))prop epsilon^(-lambda (w^((0))))
$

Therefore, the learning coefficient should be thought of as a measure of the
complexity of a model, or its "effective parameter count". Recall that $w^((0))$
was the global minimum of the loss function. Extended to any local minimum,
$w^*$, this becomes the Local Learning Coefficient.#footnote(
  [The estimator doesn't require $w^*$ is a minimum, so it can be calculated for
    any $w$, but loses its theoretical meaning@wang2024[Section 3.3]],
).
