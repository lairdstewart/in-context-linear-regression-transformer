#import "defs.typ": *

= Experimental setup

== Runs over $M$

One independent training run per $M$. Runs differ only in the task set; model
init and all other settings are identical.

Carroll et al. train 24 values of $M$, from 1 to $2^15$ plus $infinity$. That is
too expensive for me, so I train fewer. So far I only use $M = 64$.
#todo[pick the rest of the $M$ values.]

== Checkpoints

I store the full weights $w^M_t$ at each checkpoint step $t in C$, and all seeds
are fixed, so all analysis is decoupled from training.

$C$: steps 0 and $T$, every 1000 steps, and 50 log-spaced steps per decade (260
in total), so $|C| = 363$ per run. For the 172k model one checkpoint is 0.7 MB
(float32 weights), about 250 MB per run. Carroll et al. save every 100 steps and
at 1000 log-spaced steps, 2203 in total.
#todo[why sparser.]
