#import "@preview/cheq:0.2.2": checklist
#show: checklist

= To Do

- [x] finalize \# of checkpoints and checkpoint spacing to use for final
  analysis based on cost estimates $arrow$ save all checkpoints
- [x] decide whether to use the full 2.5M parameter model or 172k model based on
  cost estimates $arrow$ full model, but only use 6 task diversities: 16, 24,
  32, 46, 64, 90. This brings the cost from \$80 down to \$20.
- [ ] implement LLC calculation (mirror caroll as closely as possible)

== Speed, once the GPU is known

On the M1 Pro: \~62 ms/step (\~2.6 h per $M$, \~2.7 days for all 24 $M$s). A
forward pass is \~10x slower than its FLOPs suggest, so most time is likely
overhead.

- [ ] On the GPU: `uv sync`, `uv run pytest`, then
  `uv run python run.py configs/smoke.toml`; note steps/s and what
  `--workers auto` picks.
- [ ] If still slow, try (check each against a smoke run's loss curve):
  - `F.scaled_dot_product_attention` instead of icl's hand-written attention.
  - `torch.compile` on the model.
  - Generating batches on the GPU if CPU data generation (\~2 ms/step) becomes
    the bottleneck. Changes the random numbers, so not mid-sweep.
- [ ] If the GPU is still mostly idle with parallel workers: train all $M$s as
  one batched model (`torch.func.vmap`). Same math (Adam is per-parameter), but
  not bit-identical to separate runs and more complex checkpointing.

Note: no TF32 (PyTorch's default is off for matmuls), to keep fp32 per spec.
