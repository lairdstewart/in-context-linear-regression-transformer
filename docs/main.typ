// Entry point: preview this file. Agents edit the section files, not this one.

#set document(title: "Project docs")
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => pagebreak(weak: true) + it

#outline(depth: 2)

// Start here: research goal, current plan vs. the proposal, status
#include "overview.typ"
// To-do checklist and GPU speed notes
#include "plan.typ"
// Symbol table (math and plain-text forms) used in docs and chat
#include "notation.typ"
// Data distribution, task sets, seeds, training batches and eval sets
#include "data.typ"
// Architecture and training hyperparameters (2.65M and 172k models)
#include "model.typ"
// Runs over M, checkpoint schedule, all differences from Carroll
#include "experiment.typ"
// Code architecture: pipeline, file layout, where outputs are stored
#include "code.typ"
// Commands: setup, training (local and Modal), eval, PCA, LLC
#include "running.typ"
// Eval losses, critical time, plots, LLC method and hyperparameters
#include "evaluation.typ"
// Trajectory PCA method (features, joint PCA, plots)
#include "pca.typ"
// Fine-tuning extension: plan, setup and open questions
#include "finetune.typ"
// Course milestones in full: the proposal and the progress check
#include "history.typ"
