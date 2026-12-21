"""Compact PyTorch adaptation of the archived SimpleViT image classifier."""

import torch
from torch import nn


class Rational(nn.Module):
    """Learn a cubic numerator and a positive denominator with four coefficients each."""

    def __init__(self):
        super().__init__()
        self.coeff_numerator = nn.Parameter(torch.randn(4))
        self.coeff_denominator = nn.Parameter(torch.randn(4))

    def forward(self, x):
        a, b = self.coeff_numerator, self.coeff_denominator
        # Horner evaluation avoids allocating a full tensor for every power.
        p = a[0] + x * (a[1] + x * (a[2] + x * a[3]))
        q = x * (b[0] + x * (b[1] + x * (b[2] + x * b[3])))
        return p / (1 + q.abs())


def positions(grid):
    """2D sine and cosine coordinates in row-major patch order."""
    _, height, width, dim = grid.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=grid.device),
        torch.arange(width, device=grid.device),
        indexing="ij",
    )
    exponent = torch.arange(dim // 4, device=grid.device) / (dim // 4 - 1)
    frequency = 1.0 / (10000**exponent)
    x = x.flatten()[:, None] * frequency
    y = y.flatten()[:, None] * frequency
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1).to(grid.dtype)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, activation):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            activation,
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, scale_width):
        super().__init__()
        self.heads = heads
        self.scale = scale_width**-0.5
        self.norm = nn.LayerNorm(dim)
        inner = dim_head * heads
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x):
        batch, size, _ = x.shape
        qkv = self.to_qkv(self.norm(x)).view(batch, size, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        scores = (q @ k.transpose(-2, -1)) * self.scale
        mixed = scores.softmax(dim=-1) @ v
        return self.to_out(mixed.transpose(1, 2).reshape(batch, size, -1))


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, scale_width, hidden, activation):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList(
                [
                    Attention(dim, heads, dim_head, scale_width),
                    FeedForward(dim, hidden, activation),
                ]
            )
            for _ in range(depth)
        )

    def forward(self, x):
        for attention, feedforward in self.layers:
            x = x + attention(x)
            x = x + feedforward(x)
        return x


class SimpleViT(nn.Module):
    """One activation shared by all blocks, with mean pooling for classification."""

    def __init__(
        self,
        activation="rational",
        width=64,
        *,
        dim=32,
        depth=2,
        heads=4,
        attention_width=None,
        scale_width=None,
        patch_size=4,
        channels=3,
        classes=10,
    ):
        super().__init__()
        if min(depth, heads, width, patch_size, channels, classes) <= 0:
            raise ValueError("Model sizes must be positive")
        if dim < 8 or dim % 4 or dim % heads:
            raise ValueError(
                "Embedding width must be at least eight and divisible by four and heads"
            )
        choices = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "rational": Rational,
        }
        if activation not in choices:
            raise ValueError(f"Unknown activation: {activation}")
        self.activation = choices[activation]()
        self.patch_size, self.channels = patch_size, channels
        patch_dim = channels * patch_size**2
        head_dim = dim // heads if attention_width is None else attention_width
        scale_width = dim // heads if scale_width is None else scale_width
        if min(head_dim, scale_width) <= 0:
            raise ValueError("Head and scale widths must be positive")
        self.to_patch_embedding = nn.Sequential(
            nn.Identity(),  # Keep the original layer indices after patch extraction.
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        self.transformer = Transformer(
            dim, depth, heads, head_dim, scale_width, width, self.activation
        )
        self.linear_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != self.channels:
            raise ValueError(
                "Expected images with shape (batch, channels, height, width)"
            )
        b, c, h, w = images.shape
        p = self.patch_size
        if min(h, w) < p or h % p or w % p:
            raise ValueError(
                "Image dimensions must be positive multiples of the patch size"
            )
        patches = images.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1)
        grid = self.to_patch_embedding(patches.flatten(3))
        tokens = grid.flatten(1, 2) + positions(grid)
        return self.linear_head(self.transformer(tokens).mean(dim=1))
