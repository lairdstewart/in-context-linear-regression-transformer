#import "defs.typ": *

= Fine-tuning plan

Status: draft for review, 2026-12-15. Nothing here is implemented or run yet.

== Questions

Each pre-trained model ends in the memorization phase ($"dMMSE"_M$) on its $M$
training tasks. Fine-tuning continues training on $M$ new tasks and asks:

+ Does the model revert to ridge regression before memorizing the new tasks, or
  go straight to memorizing them?
+ How fast does each transition happen, relative to the ridge-to-memorization
  transition in pre-training?

== Setup

- Starting weights: the final checkpoint (step 150,000) of each of the six 2.65M
  runs, $M = 16, 24, 32, 46, 64, 90$, on the Modal Volume `icl-runs`.
- Data: $q'_M (S)$, uniform over a new task set $TT'_M$ of $M$ tasks drawn
  i.i.d. from $Nrm(0, I_D)$ like the original tasks. Everything else about the
  data is as in Data. Data is generated online, so there is no dataset size;
  training simply continues on the new distribution.
- Task count: the same $M$ as pre-training. Continuing on the same $M$ tasks, or
  on a subset of them, should leave the model in the memorization phase. $M$ new
  tasks makes the run directly comparable with pre-training.
- Optimizer: a fresh Adam with the pre-training hyperparameters. The checkpoints
  store only the model weights, not Adam's state.
- Learning rate: Carroll's schedule rerun from the start (linear from 0 to 0.003
  over 50k steps, then constant). The run then mirrors pre-training except for
  the initial weights.
- Baseline: the existing pre-training run with the same $M$. No fresh-init run
  on the new tasks.

== Open questions

- #todo[Number of fine-tuning steps.]
- #todo[Checkpoint schedule.]
- #todo[Eval sets: which of $DD^((1))$, $DD^((M))$ (old tasks), the new tasks
    and $DD^((infinity))$ to track, and how to define the critical time(s) for
    questions 1 and 2.]
- #todo[How to draw $TT'_M$ so it is disjoint from $TT_M$.]
