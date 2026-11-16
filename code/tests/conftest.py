import pytest

from config import Config


@pytest.fixture
def tiny_cfg() -> Config:
    """Small enough to train end to end on CPU in about a second."""
    return Config(
        Ms=(4, 8),
        num_tasks_max=64,
        d_embed=16,
        d_mlp=16,
        batch_size=32,
        steps=30,
        warmup_steps=10,
        linear_ckpt_every=10,
        resume_every=10,
    )
