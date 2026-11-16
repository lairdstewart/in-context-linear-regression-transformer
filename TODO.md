# TODO

## Speed, once the GPU is known

On the M1 Pro: ~62 ms/step (~2.6 h per M, ~2.7 days for all 24 Ms). A forward
pass is ~10x slower than its FLOPs suggest, so most time is likely overhead.

1. On the GPU: `uv sync`, `uv run pytest`, then
   `uv run python run.py configs/smoke.toml` and note steps/s and what
   `--workers auto` picks.
2. If still slow, try (check each against a smoke run's loss curve):
   - `F.scaled_dot_product_attention` instead of icl's hand-written attention.
   - `torch.compile` on the model.
   - Generating batches on the GPU if CPU data generation (~2 ms/step) becomes
     the bottleneck. Changes the random numbers, so not mid-sweep.
3. If the GPU is still mostly idle with parallel workers: train all Ms as one
   batched model (`torch.func.vmap`). Same math (Adam is per-parameter), but
   not bit-identical to separate runs and more complex checkpointing.

Note: no TF32 (PyTorch's default is off for matmuls), to keep fp32 per spec.
