from typing import Any

import pytest
import torch
import torch.nn.functional as F

import data
from config import Config
from model import (
    from_predicted_token_sequence,
    from_token_sequence,
    make_model,
    to_token_sequence,
)


def expected_num_params(cfg: Config) -> int:
    """Param count of the architecture, from the formula (no W_O)."""
    tok = cfg.d + 1  # token size
    e, h = cfg.d_embed, cfg.d_mlp
    per_block = (
        2 * 2 * e  # two LayerNorms (weight + bias)
        + 3 * e * e  # Q, K, V, no bias
        + (e * h + h)  # MLP in, with bias
        + (h * e + e)  # MLP out, with bias
    )
    return (
        tok * e  # token embedding, no bias
        + 2 * cfg.k * e  # positional embedding
        + cfg.num_layers * per_block
        + 2 * e  # final LayerNorm
        + (e * tok + tok)  # unembedding with bias
    )


def n_params(cfg: Config) -> int:
    return sum(p.numel() for p in make_model(cfg).parameters())


def test_default_is_the_172k_model() -> None:
    assert n_params(Config()) == 172_041


@pytest.mark.parametrize(
    "overrides",
    [
        {"d_embed": 256, "d_mlp": 256},  # 672k (Carroll App. I)
        {"d_embed": 512, "d_mlp": 512},  # 2.65M (Carroll's main model)
        {"num_heads": 1},
        {"num_layers": 3, "d_mlp": 64},
    ],
)
def test_param_count_formula(overrides: dict[str, Any]) -> None:
    cfg = Config(**overrides)
    assert n_params(cfg) == expected_num_params(cfg)


def test_2_65M_model_matches_carroll() -> None:
    assert n_params(Config(d_embed=512, d_mlp=512)) == 2_654_217


def test_token_layout() -> None:
    xs = torch.tensor([[[1.0, 2, 3], [2, 3, 4]]])  # B=1, K=2, D=3
    ys = torch.tensor([[[10.0], [20.0]]])
    toks = to_token_sequence(xs, ys)
    expected = torch.tensor(
        [[[0.0, 1, 2, 3], [10, 0, 0, 0], [0, 2, 3, 4], [20, 0, 0, 0]]]
    )
    assert torch.equal(toks, expected)
    xs2, ys2 = from_token_sequence(toks)
    assert torch.equal(xs2, xs) and torch.equal(ys2, ys)


def test_readout_is_first_coordinate_at_x_tokens() -> None:
    out = torch.arange(4 * 3.0).reshape(1, 4, 3)  # B=1, 2K=4, D+1=3
    ys = from_predicted_token_sequence(out)
    assert torch.equal(ys, out[:, [0, 2], :1])


def test_forward_shape() -> None:
    cfg = Config()
    xs, ys, _ = data.make_eval_set(cfg, None, 0)
    assert make_model(cfg)(xs, ys).shape == ys.shape


def test_causal_and_no_label_leak() -> None:
    """The prediction for y_k depends only on x_1, y_1, ..., x_k: changing
    y_k or anything later must not change it."""
    cfg = Config()
    model = make_model(cfg).eval()
    xs, ys, _ = data.make_eval_set(cfg, None, 0)
    k = 5
    xs2, ys2 = xs.clone(), ys.clone()
    ys2[:, k:] += 1.0  # y_k (0-indexed k) and later
    xs2[:, k + 1 :] += 1.0  # x_{k+1} and later
    with torch.no_grad():
        a, b = model(xs, ys), model(xs2, ys2)
    assert torch.allclose(a[:, : k + 1], b[:, : k + 1])
    assert not torch.allclose(a[:, k + 1 :], b[:, k + 1 :])


def test_inf_loss_at_init() -> None:
    """An untrained model predicts ~0, so its loss is ~E[y^2] = d + sigma2
    (~8.1-8.6 for d = 8). Weak: catches gross data/readout bugs only."""
    cfg = Config()
    xs, ys, _ = data.make_eval_set(cfg, None, 0)
    with torch.no_grad():
        loss = F.mse_loss(make_model(cfg)(xs, ys), ys).item()
    assert 7.5 < loss < 9.0


def test_init_is_deterministic_and_leaves_global_rng_alone() -> None:
    cfg = Config()
    before = torch.get_rng_state()
    a, b = make_model(cfg).state_dict(), make_model(cfg).state_dict()
    assert torch.equal(before, torch.get_rng_state())
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_moves_to_device_by_keyword() -> None:
    make_model(Config()).to(device="cpu")  # icl's override used to break this
