#import "@preview/merman:0.6.0": mermaid
#let diagram = mermaid.with(
  theme-preset: "editor",
  theme-appearance: "light",
  document-context: true,
)

CSCI-GA 3033 \
Final Project Progress Check \
Laird Stewart

What I've done so far:
- Implement Carroll et al. (2025)'s training pipeline of their in-context linear
  regression transformer. Figure 5 is an overview of my code architecture.
- Train a smaller (172k parameter) version of their flagship model. (They
  provide an appendix with smaller models they experimented with and this was
  one of them)
- Trained with 3 values of $M$, the task diversity. As a reminder, $M$ is the
  number of "tasks" or latent regression vectors
  $bold(y)=bold(x)^T bold(t) + epsilon$ where $epsilon ~ cal(N)(0, I)$ which are
  used to generate each batch of data. Each batch of data is comprised of $1024$
  sequences $(x_1, y_1, x_2, y_2, ... x_K, y_K)$. See figures 1, 2, 3.
- Implemented Carroll's PCA analysis. I concatenate the model's output $y$
  values for each position in a sequence for all (512) sequences of a hold-out
  test set. Each sequence is 16 $(x,y)$ pairs, so this vector is
  $16 times 512=8192$ long. Then, for every checkpoint during training stack
  these vectors into a matrix. Then normalize the columns of this matrix (each
  position in the predicted output) and run PCA on it. Note that hold-out test
  data is the same for every checkpoint. Like Carroll I find that the first
  principle component tracks development time and the second tracks the
  transition from ridge regression to memorization.


What's next
- Implement Carroll's local learning coefficient via Stochastic Gradient
  Langevin Dynamics.
- Implement my proposed "fine tuning" step where I see how quickly the model
  "relapses" to using linear regression after re-training the model on a more
  diverse task set.
- Run a larger training run in the cloud on a GPU (so far I've just used my
  laptop)
- Analyze results, write results


#figure(
  image("figures/m64-training-loss.png", width: 100%),
  caption: [Training loss for $M = 64$],
) <fig-m64-training-loss>

#figure(
  image("figures/m64-holdout-loss.png", width: 100%),
  caption: [Loss on $D(M = 64)$ and $D(infinity)$ for the $M = 64$ run. Gaussian
    smoothing in log-space. $D(infinity)$ means a new task, $bold(t)$ drawn for
    each generated sequence of data. The loss for $D(M=64)$ is higher than that
    of $D(infinity)$ at the beginning by chance: at the beginning the network
    estimates roughly $hat(y)=0$, so the loss depends on the absolute value of
    the randomly selected task vectors $bold(t)$. It could have just as likely
    been lower than $D(infinity)$
  ],
) <fig-m64-holdout-loss>

#figure(
  image("figures/holdout-loss.png", width: 100%),
  caption: [Loss on the hold-out $D(infinity)$ set for 3 training runs with
    varying task diversity, $M$. $M=16$ has much smaller task diversity, so it
    more quickly learns the "memorization" technique which is evidenced in the
    rebounding of its loss.],
) <fig-holdout-loss>

#figure(
  image("figures/pca.png", width: 100%),
  caption: [PCA],
) <fig-pca>

#figure(
  diagram(
    "flowchart LR
    cfg[\"configs/name.toml\"] --> run[\"run.py\"]
    run --> t1[\"train M=16\"]
    run --> t2[\"train M=32\"]
    run --> t3[\"train M=...\"]
    t1 & t2 & t3 --> out[(\"runs/name/M*/\")]
    out --> ev[\"eval.py\"]
    ev -->|eval.csv| out
    out --> pl[\"plot_*.py\"]",
  ),
  caption: [Code architecture. I store checkpoints regularly so that analysis
    can be done ex-post and this decouples the training from the analysis
    process. I also use fixed seeds for data generation, so I can pause and
    restart training runs.],
)
