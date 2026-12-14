// Course milestones, included verbatim. Each source also compiles on its own.

#let milestone(title, path) = {
  heading(level: 1, title)
  counter(figure.where(kind: image)).update(0)
  counter(math.equation).update(0)
  set heading(offset: 1)
  include path
}

#milestone([Proposal], "proposal/proposal.typ")
#milestone([Progress check], "progress-check/progress-check.typ")
