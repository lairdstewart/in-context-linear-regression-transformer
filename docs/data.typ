#import "defs.typ": *

= Data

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
$TT_1 subset.eq TT_2 subset.eq dots.c$. In particular, the root task $tk_1$ is
in every finite task set, so all models can be compared on the same distribution
$q(S | tk_1)$.

For $M = infinity$ there is no task set: $q_infinity (tk) = Nrm(0, I_D)$, so
each sequence gets a fresh task and no task repeats. $DD^((infinity))$ is a
dataset drawn from $q_infinity (S)$. I don't train at $M = infinity$; it is only
used for evaluation.

== Tokenization

Following Carroll et al. (App. A.2), each sequence
$S = (x_1, y_1, ..., x_K, y_K)$ is encoded as $2K$ tokens in $RR^(D+1)$: each
input $x_k$ becomes the token $(0, x_k)$ and each label $y_k$ becomes the token
$(y_k, 0, ..., 0)$.

== Eval sets <eval-sets>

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

Fine-tuning runs add a fourth set, $DD^((M))$ on the $M$ new tasks (see
Experimental setup), with key $M$, so it shares inputs and noise with $DD^((M))$
and differs only in the tasks. Their $DD^((1))$ and $DD^((M))$ are the
pre-training sets, so the two runs are scored on the same data. $DD^((1))$ is
not used to analyse fine-tuning (see Experimental setup).

$DD^((1))$ and $DD^((M))$ use the training tasks themselves (rows of the same
task array, from `seed_tasks`). Only the sequences are new: inputs, noise, and
which task each sequence gets come from `seed_eval`, not `seed_train`.

Keying by $M$ makes $DD^((1))$ and $DD^((infinity))$ identical across runs, and
$DD^((M=1)) = DD^((1))$ exactly.

== Generation: on-demand with fixed seeds

All data is generated on CPU from seeds and held in memory. Each seed goes
through `rng.derive_seed` (numpy `SeedSequence`), so `(seed, key)` pairs give
independent streams.

#figure(
  spec(
    (auto, auto, auto),
    ("Object", "Generated from", "Notes"),
    [Task array],
    [`seed_tasks`],
    [$2^15 times D$ (1 MB). $TT_M$ = first $M$ rows, which gives the nesting.],

    [New task array],
    [`seed_new_tasks`],
    [Fine-tuning only. Same shape and law; the run trains on its first $M$
      rows.],

    [Training batch $t$],
    [(`seed_train`, $t$)],
    [Rebuilt per update, so resuming reproduces the same data.],

    [Eval sets],
    [(`seed_eval`, key)],
    [Key $= M$ for $DD^((M))$, $0$ for $DD^((infinity))$. See @eval-sets.],

    [Model init],
    [`seed_init`],
    [Same for all $M$.],
  ),
  caption: [Sources of randomness.],
)

$M = infinity$ is `tasks=None`: a fresh $Nrm(0, I_D)$ task per sequence.
