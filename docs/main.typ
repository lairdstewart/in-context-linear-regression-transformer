// Entry point: preview this file. Agents edit the section files, not this one.

#set document(title: "Project docs")
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => pagebreak(weak: true) + it

#outline(depth: 2)

#include "plan.typ"
#include "notation.typ"
#include "data.typ"
#include "model.typ"
#include "experiment.typ"
#include "code.typ"
#include "running.typ"
#include "evaluation.typ"
#include "pca.typ"
#include "history.typ"
