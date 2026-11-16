"""
Model and tokenization, copied from timaeus-research/icl, commit 5baf730
(https://github.com/timaeus-research/icl), the code of Hoogland et al. 2024,
"The Developmental Landscape of In-Context Learning" (arXiv:2402.02364).

- DTransformer & co.: src/icl/regression/dtransformer.py
- InContextRegressionTransformer, to_token_sequence,
  from_predicted_token_sequence, from_token_sequence:
  src/icl/regression/model.py

The repo has no license file (GitHub reports none). Copied for private
coursework with credit; all rights remain with the original authors.

Changes from the original: type hints added, docstrings shortened, black
formatting, and InContextRegressionTransformer's `to` override and `device`
attribute removed (the override broke `.to(device=...)`; the attribute went
stale). Model logic is unchanged. `make_model` at the bottom is ours.
"""

from typing import Literal, overload

import torch
import torch.nn as nn

from config import Config
from rng import derive_seed

# --------------------------------------------------------------------------
# src/icl/regression/dtransformer.py
# --------------------------------------------------------------------------


class DTransformer(nn.Module):
    """Decoder-only, pre-LN transformer on vector tokens (nanoGPT-like, no
    dropout)."""

    def __init__(
        self,
        token_size: int,
        max_tokens: int,
        embed_size: int,
        mlp_size: int,
        num_heads: int,
        num_layers: int,
        device: str | torch.device = "cpu",
        layer_norm: bool = True,
        include_output: bool = False,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Linear(
            in_features=token_size,
            out_features=embed_size,
            bias=False,
            device=device,
        )
        self.postn_embedding = nn.Linear(
            in_features=max_tokens,
            out_features=embed_size,
            bias=False,
            device=device,
        )
        self.blocks = nn.ModuleList(
            [
                MultiHeadedCausalSelfAttentionTransformerBlock(
                    embed_size=embed_size,
                    mlp_size=mlp_size,
                    max_tokens=max_tokens,
                    num_heads=num_heads,
                    device=device,
                    layer_norm=layer_norm,
                    include_output=include_output,
                )
                for _ in range(num_layers)
            ]
        )
        # unembedding
        self.unembedding: nn.Module
        if layer_norm:
            self.unembedding = nn.Sequential(
                nn.LayerNorm(
                    normalized_shape=embed_size,
                    device=device,
                ),
                nn.Linear(
                    in_features=embed_size,
                    out_features=token_size,
                    device=device,
                ),
            )
        else:
            self.unembedding = nn.Linear(
                in_features=embed_size,
                out_features=token_size,
                device=device,
            )

        self.max_tokens = max_tokens

    def forward(self, toks: torch.Tensor) -> torch.Tensor:
        _B, T, _V = toks.shape
        assert T <= self.max_tokens, f"too many tokens! {T} > {self.max_tokens}"

        # semantic and positional token embeddings
        x_positions = self.postn_embedding.weight.T[:T, :]  # Tmax C ->   T C
        x_semantics = self.token_embedding(toks)  # B T V @ . V C -> B T C
        x = x_semantics + x_positions  # B T C + . T C -> B T C

        # apply the num_layers layers / attention blocks in sequence
        for block in self.blocks:
            x = x + block(x)  # B T C + B T C -> B T C

        # unembedding: transform back to predicted next tokens
        y = self.unembedding(x)  # B T C @ . C V -> B T V

        return y


class MultiHeadedCausalSelfAttentionTransformerBlock(nn.Module):
    def __init__(
        self,
        embed_size: int,
        mlp_size: int,
        max_tokens: int,
        num_heads: int,
        device: str | torch.device = "cpu",
        layer_norm: bool = True,
        include_output: bool = False,
    ) -> None:
        super().__init__()
        self.attention = MultiHeadedCausalSelfAttention(
            embed_size=embed_size,
            max_tokens=max_tokens,
            num_heads=num_heads,
            include_output=include_output,
            device=device,
        )
        self.compute = nn.Sequential(
            nn.Linear(embed_size, mlp_size, device=device),
            nn.ReLU(),
            nn.Linear(mlp_size, embed_size, device=device),
        )

        if layer_norm:
            self.layer_norms = nn.ModuleList(
                [
                    nn.LayerNorm(normalized_shape=embed_size, device=device)
                    for _ in ("before-attention", "before-compute")
                ]
            )
        else:
            self.layer_norms = nn.ModuleList([nn.Identity() for _ in range(2)])

        self.resid_after_attn = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B, T, C = x.shape
        x = x + self.attention(self.layer_norms[0](x))
        self.resid_after_attn(x)
        x = x + self.compute(self.layer_norms[1](x))
        return x


class MultiHeadedCausalSelfAttention(nn.Module):
    def __init__(
        self,
        embed_size: int,
        max_tokens: int,
        num_heads: int,
        device: str | torch.device = "cpu",
        include_output: bool = False,
    ) -> None:
        super().__init__()
        # validate dimensions
        if embed_size % num_heads:
            raise ValueError("num_heads must divide embed_size")

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_size = embed_size // num_heads
        # batched key/query/value projections
        self.attention = nn.Linear(
            in_features=embed_size,
            out_features=3 * embed_size,
            bias=False,
            device=device,
        )
        self.attention_softmax = nn.Softmax(dim=-1)

        # precompute causal mask
        mask_shape = (max_tokens, max_tokens)
        causal_mask = torch.log(
            torch.tril(torch.ones(mask_shape, device=device))
        )
        self.causal_mask: torch.Tensor
        self.register_buffer("causal_mask", causal_mask)
        # precompute attention normalisation factor
        self.attention_scale = self.head_size**0.5

        self.include_output = include_output

        if self.include_output:
            self.output = nn.Linear(
                in_features=embed_size,
                out_features=embed_size,
                bias=False,
                device=device,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # unpack dimensions
        B, T, C = x.size()  # batch size, num_tokens, embed_size
        H = self.num_heads  # num_heads
        c = self.head_size  # head size

        # perform Q, K, V transforms, all at once
        Q, K, V = (
            self.attention(x)  # B T C @ C 3C  -> B T 3C
            .view(B, T, H, 3 * c)  #               -> B T H 3c
            .transpose(-2, -3)  #               -> B H T 3c
            .split(c, dim=-1)  #               -> (B H T c) * 3
        )
        # now Q, K, V are each of shape (B, H, T, c)

        # compute affinities, scaled and with causal mask
        A = Q @ K.transpose(-2, -1)  # B H T c @ B H c T -> B H T T
        A = A / self.attention_scale  # B H T T / . . . T -> B H T T
        A = A + self.causal_mask[:T, :T]  # B H T T + . . T T -> B H T T

        # convert affinities to mixing weights and mix value vectors
        p = self.attention_softmax(A)
        y = p @ V  # B H T T @ B H T c -> B H T c

        # recombine / concatenate heads into new embedding
        y = (
            y.transpose(-3, -2)  #    B H T c -> B T H c
            .contiguous()  # -> (make underlying memory match view)
            .view(B, T, C)  # -> B T C
        )

        if self.include_output:
            y = self.output(y)

        return y

    @property
    def qkv(self) -> tuple[torch.Tensor, ...]:
        return (
            self.attention(
                torch.eye(self.embed_size, device=self.attention.weight.device)
            )
            .view(self.num_heads, 3 * self.head_size)
            .split(self.head_size, dim=-1)
        )


# --------------------------------------------------------------------------
# src/icl/regression/model.py
# --------------------------------------------------------------------------


class InContextRegressionTransformer(torch.nn.Module):
    """Transformer for in-context linear regression.

    task_size: D. max_examples: K. embed_size: d_embed. mlp_size: d_MLP.
    include_output: whether attention has an output projection W_O.
    """

    def __init__(
        self,
        task_size: int,
        max_examples: int,
        embed_size: int,
        mlp_size: int,
        num_heads: int,
        num_layers: int,
        device: str | torch.device = "cpu",
        layer_norm: bool = True,
        include_output: bool = False,
    ) -> None:
        super().__init__()
        self.token_sequence_transformer = DTransformer(
            token_size=1 + task_size,  # task_size for x + 1 for y
            max_tokens=2 * max_examples,  # one x + one y per example
            embed_size=embed_size,
            mlp_size=mlp_size,
            num_heads=num_heads,
            num_layers=num_layers,
            device=device,
            layer_norm=layer_norm,
            include_output=include_output,
        )
        self.task_size = task_size
        self.max_examples = max_examples
        self.embed_size = embed_size
        self.mlp_size = mlp_size
        self.num_heads = num_heads
        self.num_layers = num_layers

    def forward(self, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        """xs (B, K, D), ys (B, K, 1) -> predicted ys (B, K, 1)."""
        # input validation
        B, K, D = xs.shape
        assert (
            K <= self.max_examples
        ), f"too many examples for model {K} > {self.max_examples}. Shape: {xs.shape} and {ys.shape}"
        assert (
            D == self.task_size
        ), f"incorrect input size for model {D} != {self.task_size}. Shape: {xs.shape} and {ys.shape}"
        B_, K_, _1 = ys.shape
        assert (
            B == B_
        ), f"batch size mismatch b/w xs:{B} and ys:{B_}. Shape: {xs.shape} and {ys.shape}"
        assert (
            K == K_
        ), f"num_examples mismatch b/w xs:{K} and ys:{K_}. Shape: {xs.shape} and {ys.shape}"
        assert _1 == 1, f"ys should be scalars. Shape: {ys.shape}"

        # encode examples as token sequence
        toks = to_token_sequence(xs, ys)

        # run dtransformer to predict next tokens
        toks_pred = self.token_sequence_transformer(toks)
        # decode y predictions from next-token-prediction
        ys_pred = from_predicted_token_sequence(toks_pred)
        return ys_pred


def to_token_sequence(xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """xs (B, K, D), ys (B, K, 1) -> toks (B, 2K, D+1).

    Alternating tokens [0, x_1..x_D] and [y, 0..0].
    """
    B, K, D = xs.shape
    # convert to input-output pairs (of the form [ 0 x1 .. xD  y 0 .. 0 ])
    xys = torch.cat(
        [
            torch.zeros_like(ys),  #   B K 1
            xs,  # | B K D
            ys,  # | B K 1
            torch.zeros_like(xs),  # | B K D
        ],
        dim=-1,
    )  # -> B K 2D+2
    # convert to token sequences (alternating [ 0 x1 .. xD ], [ y 0 .. 0 ])
    toks = xys.reshape(B, 2 * K, D + 1)
    return toks


@overload
def from_predicted_token_sequence(
    toks: torch.Tensor, return_xs: Literal[False] = False
) -> torch.Tensor: ...
@overload
def from_predicted_token_sequence(
    toks: torch.Tensor, return_xs: Literal[True]
) -> tuple[torch.Tensor, torch.Tensor]: ...
def from_predicted_token_sequence(
    toks: torch.Tensor, return_xs: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Model outputs (B, 2K, D+1) -> predicted ys (B, K, 1).

    ys are the first coordinate of the outputs at the x-token positions
    (0, 2, 4, ...). Not an inverse of `to_token_sequence`; for that use
    `from_token_sequence`.
    """
    # ys: head of every even-indexed token for every sequence in batch
    ys = toks[:, 0::2, :1]
    if not return_xs:
        return ys
    else:
        # xs: tail of every odd-indexed token for every sequence in batch
        xs = toks[:, 1::2, 1:]
        return ys, xs


def from_token_sequence(
    toks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `to_token_sequence`: toks (B, 2K, D+1) -> xs, ys."""
    # xs: tail of every even-indexed token for every sequence in batch
    xs = toks[:, 0::2, 1:]
    # ys: head of every odd-indexed token for every sequence in batch
    ys = toks[:, 1::2, :1]
    return xs, ys


# --------------------------------------------------------------------------
# Project-specific constructor (not from icl)
# --------------------------------------------------------------------------


def make_model(cfg: Config) -> InContextRegressionTransformer:
    """Model with sizes from cfg, no W_O.

    Initialized on CPU from cfg.seed_init so init is the same on every device
    and for every M. The global RNG state is restored afterwards.
    """
    with torch.random.fork_rng(devices=[]):  # leave global RNG untouched
        torch.manual_seed(derive_seed(cfg.seed_init))
        return InContextRegressionTransformer(
            task_size=cfg.d,
            max_examples=cfg.k,
            embed_size=cfg.d_embed,
            mlp_size=cfg.d_mlp,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            device="cpu",
            layer_norm=True,
            include_output=False,
        )
