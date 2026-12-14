"""
SGLD sampler, copied from timaeus-research/icl, commit 5baf730
(https://github.com/timaeus-research/icl), the code of Hoogland et al. 2024,
"The Developmental Landscape of In-Context Learning" (arXiv:2402.02364):
src/icl/analysis/sgld.py.

The repo has no license file (GitHub reports none). Copied for private
coursework with credit; all rights remain with the original authors.

Changes from the original: the inverse temperature is passed directly as
`nbeta` (the original's num_samples / temperature); weight decay, the bounding
box and `noise_level` (always 0, None and 1 in Hoogland's LLC sweeps) are
removed; the noise takes an optional `torch.Generator` so chains are
reproducible; type hints added. The update is unchanged:

    w <- w - eps/2 * (nbeta * grad + gamma * (w - w*)) + sqrt(eps) * N(0, I)

where w* is the parameters when the optimizer is constructed.
"""

from collections.abc import Iterable

import torch


class SGLD(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float,
        nbeta: float,
        elasticity: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        """lr: step size epsilon. nbeta: n * beta. elasticity: gamma."""
        defaults = dict(lr=lr, nbeta=nbeta, elasticity=elasticity)
        super().__init__(params, defaults)
        self.generator = generator
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["initial_param"] = p.data.clone().detach()

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # type: ignore[override]
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                dw = p.grad.data * group["nbeta"]
                if group["elasticity"] != 0:
                    initial_param = self.state[p]["initial_param"]
                    dw.add_(p.data - initial_param, alpha=group["elasticity"])
                p.data.add_(dw, alpha=-0.5 * group["lr"])
                noise = torch.randn(
                    dw.size(),
                    generator=self.generator,
                    device=dw.device,
                    dtype=dw.dtype,
                )
                p.data.add_(noise, alpha=group["lr"] ** 0.5)
