#set math.equation(numbering: "(1)")
#let nonum(body) = math.equation(block: true, numbering: none, body)

/*
You need to conduct a research project on machine learning. You may work
individually or in pairs. All parts of the project are submitted by email to the
instructor. This course is intended to prepare you for Ph.D.-level research in
machine learning. Consequently, in terms of both scope and quality, your project
should be appropriate for a strong conference in machine learning. Your project
should engage with machine learning topics at methodological or low level (i.e.,
it should do more than "just call APIs"), feel free to ask if you're unsure if
something is acceptable. The project proposal will be due on October 5, and is
worth 5% of the final grade. Please concisely describe what your project is
about, some related works (no need to be thorough yet), what is your execution
plan, what do you expect to learn/contribute, and how are you going to evaluate
your results. We expect the proposal to be 2 to 4 pages (excluding references).
*/

CSCI-GA 3033 - Honors Machine Learning\
Project Proposal\
October 7th, 2026\
Laird Stewart\

= Topic Motivation & Sitution

It's been observed that across different architectures, the internal
representations of large AI models converge@huh2024. For example, generative
image models with different architectures generate very similar appearing
images@betker2023. Some therefore argue that the best way to understand deep
neural networks is to study the data they are trained on. In particular, the
relationship between statistical structure in the training data, the loss
landscape and algorithmic structures in the learned model.

Lehalleur and co-authors argue further that understanding this relationship is
central to AI alignment@lehalleur2025. According to Leech and co-authors'
ontology of technical AI safety @shallow2025, this line of research fits into
the broader category of "learning dynamics and developmental interpretability".
The goal of this agenda is to understand and identify key structural changes in
the algorithmic structures within the learned model (e.g., grokking) during
training. This could allow AI developers to predict and understand when
dangerous capabilities emerge. A theory of learning dynamics may also help
analyze (historically non-robust @siddiqui2026) LLM unlearning techniques by
identifying the "inverse" of these developmental structural shifts to understand
what has been unlearned. This work also fits within the scope of the recently
proposed field of learning mechanics@simon2026.

Insofar as this research agenda is technically interesting, greenfield, and
potentially impactful for AI alignment, it's an area of research I hope to
explore during my time at NYU.

= Project Overview

I plan to extend a paper written by Carroll et al. 2025 @carroll2025 which in
turn builds upon an earlier paper by Raventós et al. 2023 @raventos2023 that
explores the behavior of "in-context linear regression transformers". These
models have a vocabulary of the real numbers and are trained on sequences $S$ of
input-output pairs drawn from a linear function with Gaussian noise:

$ S = (x_1, y_1, ..., x_16, y_16) in (RR^8 times RR)^16 $

At inference time, the model is provided a new sequence $(x_1, y_1, ..., x_16)$
and predicts $y_16$. With varied enough training data, the model performs a
ridge regression in-context. That is, the model internally estimates the
parameters of the underlying linear model using ridge regression and then uses
them to predict the target variable. This behavior clearly generalizes to
sequences generated from linear models not present in the training data.

However, if the training data has limited "task diversity", that is, a finite
set of latent regression vectors $t_1, t_2,...t_M$ used to generate it:

$ x_k tilde.op cal(N)(0, I_8), y_k tilde.op cal(N)(t^top x_k, 0.125) $

the model will learn instead memorize the latent vectors $t_1,...t_M$ along with
an algorithm to recover them from the first 15 input-output pairs. They call
this a _discrete minimum mean squared error_ predictor, $"dMMSE"_M$. This
reduces training loss because the model sees multiple sequences $S_i$ generated
from the same latent vector $t$, so it can more accurately estimate $t$ than is
possible in-context using only 15 samples.

One interesting finding from Raventós@raventos2023 is that for intermediate
values of $M$, the model learns the ridge regression method before it learns the
memorization method. This can be thought of as a sort of "reverse grokking".
Instead of starting out memorizing the answer to specific instances and later
learning a general algorithm, the model does the opposite. Carroll@carroll2025
performs a deep exploration of these learning dynamics. They use a method called
"trajectory principle component analysis" to look at the model
(weights/activiations?) and tell if the function it is implementing is a
ridge-regression or $"dMMSE"_M$. I'm still learning how this works, so I won't
go into detail here, but I expect to learn about it during the course of the
project.

#figure(
  grid(
    columns: 2,
    gutter: 1em,
    image("carroll2025-figure-1a.png"), image("carroll2025-figure-1c.png"),
  ),
  caption: [(left) test loss vs. training steps across task diversity (right)
    primary components from trajectory PCA. Both figures from from Carroll
    2025],
)

In the left of Figure 1, this structural shift from regression to $"dMMSE"_M$ is
visible in the "rebounding" of each of these curves. On the right, the two
principal components represent some space in which the possible algorithmic
structures live with the ridge (square) and $"dMMSE"_M$ (diamond) labeled. The
intermediate task-diversity trajectories initially near the ridge solution
before asymptoting at their respective $"dMMSE"_M$ solutions.

My proposed extension is to take the final model corresponding to each varying
task-diversity dataset, and fine tune them on new dataset with new latent
regression vectors $t'_1, t'_2, ... t'_N$ where $N<M$. The question is whether
models in the intermediate-task-diversity range will revert back to the
ridge-regression structure and if so, how quickly will this occur relative to
the pre-training development-transition. I will explore using a different number
of new latent vectors $N$ in my fine-tuning dataset.

#figure(
  image("figure-2.png", width: 80%),
  caption: [Fine-tuning loss dynamics?],
)

To evaluate my results I will use the same loss function and PCA analysis used
by Carroll. While the setting isn't exactly the same, this analysis of
fine-tuning a learned model to revert a learned transition is reminiscent of
other fine tuning results in alignment@qi2023 and unlearning@siddiqui2026. These
are possible directions for a discussion section at the end of the paper.


= Execution Plan

I don't have a partner for this project. My plan is as follows:
+ Reproduce Carroll's training setup
+ Implement the fine-tuning stage
+ Analyze model performance as the loss on the test set vs. \# of fine-tuning
  steps
+ Implement Carroll's trajectory PCA
+ Apply trajectory PCA to analyze the fine-tuning stage

Steps 4 and 5 are stretch goals. I don't have a great sense yet how difficult
the first three will be. I expect most of the effort will involve step \#1. I
hope to have this complete by the mid-project check-in on November 12th. The
authors report needing 3-4 TPU hours. If I analyze 5 of the "interesting" values
of task-diversity, $M$, adding on post-training (assuming it takes half as long
as pre-training), this will take a minimum of 25 TPU hours. Adding what's
required to reproduce some of Carroll's results and budgeting for hiccups, this
will likely look more like 100 TPU hours. Hopefully I can use NYU's torch for
some of this (I have access through another class). If not, this would cost
\~\$200 on public cloud providers which I could pay out of pocket or potentially
tap an existing grant I have for my Master's program.

= Goals

Over the course of this project I hope to

- Gain an introductory understanding of singular learning theory (required to
  understand the loss/complexity tradeoff in Carroll 2025 @carroll2025 section
  5.)
- Learn how to use NYU's Torch compute cluster
- Learn the basics of PyTorch for training transformers

#bibliography("refs.bib", style: "ieee")


/*
= Archive

Ways to find a topic
- Look at open problems in a survey paper
- Look at a paper's limitations section
- Find an interesting paper then look for ways to extend it or invalidate it
- Copy a professor or lab's research question/agenda

#link("Shallow Review of Technical AI Safety, 2025")[
  https://shallowreview.ai/overview]

#link("Recommendations for Technical AI Safety Research Directions")[
  https://alignment.anthropic.com/2025/recommended-directions/
]

https://arxiv.org/pdf/2501.17745

possible agendas

- learning dynamics
- singular learning theory

- Weak to strong generalization using linear models.
- Machine unlearning on non-convex loss functions. Perhaps based on this paper:
  https://arxiv.org/abs/2505.22310

- Data poisoning defense -> boring, don't get the ToC
- Reverse engineering
- Extracting latent knowledge
- representation structure and geometry

idk RL ...
- Assistance games, assistive agents
- Mild optimization
- RL Safety

Idea: machine unlearning for non-convex losses

gradient descent methods for machine unlearning.

#link(
  "Machine Unlearning Doesn't Do What You Think: Lessons for Generative AI
Policy and Research",
)[https://arxiv.org/abs/2412.06966]

- Survey of the motivation and current pitfalls of machine unlearning.

#link(
  "Rethinking LLM Unlearning Objectives: A Gradient Perspective and Go Beyond",
)[https://arxiv.org/abs/2502.19301]

- Introduces the G-effect toolkit which is a method for comparing the
  performance of different unlearning methods. Also discusses other baselines
  for comparison.

#link(
  "From Dormant to Deleted: Tamper-Resistant Unlearning Through Weight-Space
Regularization",
)[https://arxiv.org/abs/2505.22310]

- claude suggested for the project, could be extended

#link(
  "Remember what you want to forget (Kamath)",
)[references/NeurIPS-2021-remember-what-you-want-to-forget-algorithms-for-machine-unlearning-Paper.pdf]

- only applies to models with convex losses (not neural networks)


"Methodological level" means your contribution is to how learning works or is
done, not just to what a model outputs when you use it.

In practice, the project changes or analyzes some part of the learning pipeline:
the objective, the training procedure or optimizer, the architecture, the data
distribution, or the theory of why a method succeeds or fails. You would
typically need access to weights, gradients or training runs.

The contrast Kamath draws is with "just calling APIs." For example, prompting a
frontier model and reporting what it says treats the model as a black box, so it
falls short. Proposing an unlearning objective, or proving when weak-to-strong
generalization succeeds, does not.

A useful test: would your result still mean something if the specific model you
used disappeared tomorrow? If the insight is about a method or a mechanism, yes.
If it's about one product's behaviour, probably not.
*/
