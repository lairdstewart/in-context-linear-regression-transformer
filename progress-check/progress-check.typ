#import "@preview/merman:0.6.0": mermaid
#let diagram = mermaid.with(
  theme-preset: "editor",
  theme-appearance: "light",
  document-context: true,
)

#figure(
  image("figures/m64-training-loss.png", width: 100%),
  caption: [Training loss for $M = 64$ over 150k steps (raw and EMA, log
    scale).],
) <fig-m64-training-loss>

#figure(
  image("figures/m64-holdout-loss.png", width: 100%),
  caption: [Loss on $D(M = 64)$ and $D(infinity)$ for the $M = 64$ run, smoothed
    in log-time. $D(infinity)$ loss bottoms out at $t_"crit" = 9484$ and then
    rises while $D(64)$ loss keeps falling.],
) <fig-m64-holdout-loss>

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
  caption: [One config, one run per $M$ (in parallel), then post-hoc eval and
    plots.],
)
