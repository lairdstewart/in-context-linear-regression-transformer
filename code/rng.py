"""
Seed handling. Every config seed goes through `derive_seed`, so all four
(init, tasks, train, eval) are turned into PyTorch seeds the same way.
"""

import numpy as np
import torch


def derive_seed(*seed: int) -> int:
    """64-bit seed from one or more ints via numpy's SeedSequence.

    (3, 1) and (3, 2) give unrelated seeds, so per-step streams are
    independent.
    """
    return int(
        np.random.SeedSequence(list(seed)).generate_state(1, np.uint64)[0]
    )


def make_generator(*seed: int) -> torch.Generator:
    """CPU generator seeded with derive_seed(*seed)."""
    return torch.Generator().manual_seed(derive_seed(*seed))
