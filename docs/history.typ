#let repo = "https://github.com/lairdstewart/in-context-linear-regression-transformer/blob/main/"

= History

Course milestones. Each is a standalone Typst document; compile it on its own.

/ Proposal (due 2026-10-05): #link(
    repo + "proposal/proposal.typ",
  )[`proposal/proposal.typ`]. Motivation, project overview, execution plan and
  goals.
/ Progress check (2026-12-14): #link(
    repo + "progress-check/progress-check.typ",
  )[`progress-check/progress-check.typ`]. Training pipeline implemented, 172k
  model trained for 3 values of $M$, trajectory PCA implemented. Next: LLC via
  SGLD, the fine-tuning experiment, a larger GPU run.
