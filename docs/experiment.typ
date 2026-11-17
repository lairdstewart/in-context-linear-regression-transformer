#import "defs.typ": *

= Experimental setup

== Data distribution

A task is a latent regression vector $tk in RR^D$. Given a task, a sequence
$x_k tilde q(x) = Nrm(0, I_D)$ and
$y_k tilde q(y | x_k, tk) = Nrm(tk^top x_k, sigma^2)$. This defines $q(S | tk)$.
Combining it with a task distribution $q(tk)$ gives the data distribution
$q(S) = q(S | tk) q(tk)$. A dataset $DD = {S^i}_(i=1)^N$ is drawn by sampling a
task $tk^i tilde q(tk)$ and then a sequence $S^i tilde q(S | tk^i)$,
independently for each $i$.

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

== Task diversity and nesting

The task distribution depends on the task diversity $M in NN$. Fix one unbounded
i.i.d. sequence of tasks $tk_1, tk_2, ... tilde Nrm(0, I_D)$. For finite $M$,
the task set is $TT_M = {tk_1, ..., tk_M}$ and $q_M (tk) = "Uniform"(TT_M)$.
Write $q_M (S)$ for the resulting data distribution and $DD^((M))$ for a dataset
drawn from it.

The task sets are nested by construction:
$TT_1 subset.eq TT_2 subset.eq dots.c subset.eq TT_infinity$. In particular, the
root task $tk_1$ is in every task set, so all models can be compared on the same
distribution $q(S | tk_1)$.

#todo[define $DD^((infinity))$.]

== Tokenization

Following Carroll et al. (App. A.2), each sequence
$S = (x_1, y_1, ..., x_K, y_K)$ is encoded as $2K$ tokens in $RR^(D+1)$: each
input $x_k$ becomes the token $(0, x_k)$ and each label $y_k$ becomes the token
$(y_k, 0, ..., 0)$. The prediction $hat(y)_k$ is the first coordinate of the
model's output at the token for $x_k$ (positions $0, 2, 4, ...$). All other
output coordinates are ignored in both training and evaluation.

== Runs over $M$

One independent training run per $M$. Runs differ only in the task set; model
init and all other settings are identical.

Carroll et al. train 24 values of $M$, from 1 to $2^15$ plus $infinity$. That is
too expensive for me, so I train fewer. So far I only use $M = 64$.
#todo[pick the rest of the $M$ values.]

== Checkpoints

I save checkpoints at steps 0 and $T$, every 1000 steps, and at 50 log-spaced
steps per decade (260 in total). That is 363 checkpoints per run. Carroll et al.
save every 100 steps and at 1000 log-spaced steps, 2203 in total.
#todo[why sparser.]
