import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import data
from config import Config
from llc import LLCConfig, estimate_llc, llc_path, llc_run, sample_chain
from model import make_model
from sgld import SGLD
from train import train

TINY_LLC = LLCConfig(
    num_chains=2, burnin=5, draws=10, batch_size=8, eval_size=64
)


def test_sgld_update_matches_formula() -> None:
    w_star = torch.tensor([1.0, -2.0, 0.5])
    p = torch.nn.Parameter(w_star.clone())
    eps, nbeta, gamma = 0.01, 30.0, 0.5
    gen = torch.Generator().manual_seed(0)
    opt = SGLD([p], lr=eps, nbeta=nbeta, elasticity=gamma, generator=gen)
    for _ in range(2):  # second step also tests the pull back toward w*
        w = p.detach().clone()
        peek = torch.Generator().set_state(gen.get_state())
        noise = torch.randn(3, generator=peek)
        opt.zero_grad()
        (p**2).sum().backward()  # grad = 2w
        opt.step()
        expected = w - eps / 2 * (nbeta * 2 * w + gamma * (w - w_star))
        expected += eps**0.5 * noise
        assert torch.allclose(p.detach(), expected, atol=1e-6)


def test_quadratic_llc_is_half_dim() -> None:
    """For l(w) = |w|^2 / 2 (regular, d parameters) the LLC is d / 2."""
    d = 10
    model = torch.nn.Linear(d, 1, bias=False)
    torch.nn.init.zeros_(model.weight)  # w* = 0, l(w*) = 0
    lcfg = LLCConfig(burnin=500, draws=20_000, nbeta=100.0, epsilon=1e-3)

    def batch_loss(m: torch.nn.Module) -> torch.Tensor:
        return 0.5 * (m.weight**2).sum()

    gen = torch.Generator().manual_seed(0)
    losses = sample_chain(model, batch_loss, lcfg, gen)
    llc = lcfg.nbeta * losses[lcfg.burnin :].mean().item()
    assert llc == pytest.approx(d / 2, rel=0.1)
    assert torch.equal(model.weight, torch.zeros(1, d))  # w* untouched


def test_estimate_llc_shapes_and_mean(tiny_cfg: Config) -> None:
    model = make_model(tiny_cfg)
    tasks = data.make_task_array(tiny_cfg)[:4]
    res = estimate_llc(model, tasks, tiny_cfg, TINY_LLC, "cpu")
    tr = res["traces"]
    assert isinstance(tr, np.ndarray)
    assert tr.shape == (2, 15)
    draws_mean = tr[:, TINY_LLC.burnin :].mean()
    assert res["llc"] == pytest.approx(
        TINY_LLC.nbeta * (draws_mean - res["init_loss"])
    )
    assert np.mean(res["llc_chains"]) == pytest.approx(res["llc"])
    # Chains differ (own batches and noise) and are reproducible.
    assert not np.array_equal(tr[0], tr[1])
    again = estimate_llc(model, tasks, tiny_cfg, TINY_LLC, "cpu")
    assert np.array_equal(tr, again["traces"])


def test_llc_run_writes_final_checkpoint(
    tiny_cfg: Config, tmp_path: Path
) -> None:
    out = tmp_path / "M4"
    train(tiny_cfg, 4, out, "cpu")
    llc_run(out, None, TINY_LLC, "cpu")
    path = llc_path(out, tiny_cfg.steps)
    f = np.load(path)
    assert f["traces"].shape == (2, 15)
    assert json.loads(str(f["config"])) == dataclasses.asdict(TINY_LLC)
    mtime = path.stat().st_mtime_ns
    llc_run(out, None, TINY_LLC, "cpu")  # existing result is skipped
    assert path.stat().st_mtime_ns == mtime
