#import "@preview/cheq:0.2.2": checklist
#show: checklist

= Plan

- [x] implement carroll25's training pipeline for 172k model
- [ ] run training pipeline for 3Ms with 172k model
- [ ] research/decide on which gpu cloud provider to use for larger training
  runs
- [ ] implement trajectory PCA analysis from carroll25. done ex-post from
  training
- [ ] test PCA locally
- [ ] implement LLC SGLD complexity based estimate from carroll25. done ex-post
  from training
- [ ] test LLC analysis locally
- [ ] implement "finetuning" idea where ... need to do more thinking exactly
  what this will look like
- [ ] test that finetuning locally
- [ ] run larger run (more Ms? larger model?) + finetuning, store checkpoints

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
