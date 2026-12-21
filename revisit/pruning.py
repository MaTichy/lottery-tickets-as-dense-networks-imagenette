"""Paired L1 selection, full parameter rewinding and physical packing.

All cuts use original dense coordinates. Create a fresh optimizer after a cut
or packing, since the underlying parameter objects can change.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils import prune


@dataclass(frozen=True)
class Selection:
    """One block. Attention indices retain their head and original coordinate."""

    ff: torch.Tensor
    qk: torch.Tensor
    vo: torch.Tensor


def initialization(model):
    """Call before training, while the model is still dense."""
    return {key: p.detach().clone() for key, p in model.named_parameters()}


def _top(scores, count, previous):
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite magnitude")
    if previous is not None:
        eligible = torch.zeros_like(scores, dtype=torch.bool).scatter_(
            -1, previous, True
        )
        scores = scores.masked_fill(~eligible, -torch.inf)
    return (
        scores.argsort(dim=-1, descending=True, stable=True)[..., :count].sort().values
    )


def _mask(layer, name, values):
    """Replace masks between rounds without stacking pruning hooks."""
    if hasattr(layer, name + "_orig"):
        prune.remove(layer, name)
    prune.custom_from_mask(layer, name, values.expand_as(getattr(layer, name)))


def _stored(layer):
    # The derived weight can be stale immediately after optimizer.step().
    return getattr(layer, "weight_orig", layer.weight)


def _masks(attention, ff, ids):
    up, down = ff.net[1], ff.net[3]
    qkv, out = attention.to_qkv, attention.to_out
    width = out.in_features // attention.heads

    def indicator(indices):
        return out.weight.new_zeros(attention.heads, width).scatter_(-1, indices, 1)

    ff_mask = torch.zeros_like(up.bias).scatter_(0, ids.ff, 1)
    qk, vo = indicator(ids.qk), indicator(ids.vo)
    rows = torch.stack((qk, qk, vo)).reshape(-1, 1)
    return (
        (up, "weight", ff_mask[:, None]),
        (up, "bias", ff_mask),
        (down, "weight", ff_mask[None, :]),
        (qkv, "weight", rows),
        (out, "weight", vo.reshape(1, -1)),
    )


def _check_indices(indices, prefix, limit, device):
    """Validate each row before scatter can collapse repeated coordinates."""
    if (
        not isinstance(indices, torch.Tensor)
        or indices.dtype != torch.long
        or indices.device != device
        or indices.ndim != len(prefix) + 1
        or indices.shape[:-1] != prefix
        or not 0 < indices.shape[-1] <= limit
    ):
        raise ValueError("Invalid survivor index shape, device or dtype")
    ordered = indices.sort(dim=-1).values
    if (
        (ordered[..., 0] < 0).any()
        or (ordered[..., -1] >= limit).any()
        or (ordered[..., 1:] == ordered[..., :-1]).any()
    ):
        raise ValueError("Survivor indices must be distinct and in range per row")


def _check_masks(net, selection):
    for (att, ff), ids in zip(net.transformer.layers, selection, strict=True):
        up = ff.net[1]
        _check_indices(ids.ff, (), up.out_features, up.weight.device)
        width = att.to_out.in_features // att.heads
        for rows in (ids.qk, ids.vo):
            _check_indices(rows, (att.heads,), width, att.to_out.weight.device)
        if ids.qk.shape != ids.vo.shape:
            raise ValueError("Query/key and value/output widths must match")
        for layer, key, mask in _masks(att, ff, ids):
            current = getattr(layer, key + "_mask", None)
            if current is None or not torch.equal(current, mask.expand_as(current)):
                raise ValueError("Selection does not match the active masks")


@torch.no_grad()
def cut(model, original, ff_keep, head_keep, previous=None):
    """Rank the trained model, restrict to survivors, then restore every trainable value."""
    layers = model.transformer.layers
    if previous is not None:
        _check_masks(model, previous)
    elif hasattr(layers[0][0].to_qkv, "weight_mask"):
        raise ValueError("Supply the previous selection for an iterative cut")
    live = {k.removesuffix("_orig"): p for k, p in model.named_parameters()}
    if live.keys() != original.keys() or any(
        live[k].shape != original[k].shape for k in live
    ):
        raise ValueError("The initialization must match the dense model")

    selected = []
    for i, (att, ff) in enumerate(layers):
        old = previous[i] if previous is not None else None
        up, down = ff.net[1], ff.net[3]
        f = len(old.ff) if old else up.out_features
        d = old.qk.shape[-1] if old else att.to_out.in_features // att.heads
        if not (0 < ff_keep < f and 0 < head_keep < d):
            raise ValueError("Both dimensions must shrink at each cut")
        scores = _stored(up).abs().sum(1) * _stored(down).abs().sum(0)
        q, k, v = _stored(att.to_qkv).abs().sum(1).reshape(3, att.heads, -1)
        out = _stored(att.to_out).abs().sum(0).reshape_as(v)
        selected.append(
            Selection(
                _top(scores, ff_keep, old.ff if old else None),
                _top(q * k, head_keep, old.qk if old else None),
                _top(v * out, head_keep, old.vo if old else None),
            )
        )
    model.zero_grad(set_to_none=True)
    for (att, ff), ids in zip(layers, selected, strict=True):
        for layer, key, mask in _masks(att, ff, ids):
            _mask(layer, key, mask)
    for name, p in model.named_parameters():
        p.copy_(original[name.removesuffix("_orig")])
    # Refresh the effective tensors immediately. Pre-hooks maintain them on later calls.
    for (att, ff), ids in zip(layers, selected, strict=True):
        for layer, key, _ in _masks(att, ff, ids):
            getattr(layer, key).copy_(
                getattr(layer, key + "_orig") * getattr(layer, key + "_mask")
            )
    return selected


@torch.no_grad()
def pack(model, selected):
    """Physically shrink a masked model in place, retaining its original attention scale."""
    _check_masks(model, selected)
    for (att, ff), ids in zip(model.transformer.layers, selected, strict=True):
        for layer, key, _ in _masks(att, ff, ids):
            prune.remove(layer, key)
        up, down = ff.net[1], ff.net[3]
        up.weight = nn.Parameter(up.weight[ids.ff].clone())
        up.bias = nn.Parameter(up.bias[ids.ff].clone())
        down.weight = nn.Parameter(down.weight[:, ids.ff].contiguous())
        up.out_features = down.in_features = len(ids.ff)
        qkv, out = att.to_qkv, att.to_out
        size = out.in_features // att.heads
        offsets = torch.arange(att.heads, device=ids.qk.device)[:, None] * size
        qk = (ids.qk + offsets).flatten()
        vo = (ids.vo + offsets).flatten()
        rows = torch.cat((qk, qk + out.in_features, vo + 2 * out.in_features))
        qkv.weight = nn.Parameter(qkv.weight[rows].contiguous())
        out.weight = nn.Parameter(out.weight[:, vo].contiguous())
        qkv.out_features = rows.numel()
        out.in_features = vo.numel()
    return model
