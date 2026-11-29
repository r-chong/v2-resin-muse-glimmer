"""Triton kernels for the Muse Glimmer forward pass.

Each kernel reproduces the pinned reference's rounding sequence. Muse's norms
normalize in FP32 and round once on output, and the 3.87 QK factor multiplies an
already rounded BF16 query, so the kernels round in the same places.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _rms_norm_kernel(
    X,
    SCALE,
    RES,
    OUT,
    x_row_stride,
    res_row_stride,
    out_row_stride,
    width,
    eps,
    HAS_SCALE: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(X + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    inverse = tl.math.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    y = x * inverse
    if HAS_SCALE:
        y = y * tl.load(SCALE + cols, mask=mask, other=0.0)
    # The reference rounds the normalized sub-layer output before the residual.
    y = y.to(tl.bfloat16)
    if HAS_RES:
        residual = tl.load(RES + row * res_row_stride + cols, mask=mask, other=0.0)
        y = (y.to(tl.float32) + residual.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + row * out_row_stride + cols, y, mask=mask)


def rms_norm(
    hidden: Tensor,
    scale: Tensor | None,
    eps: float,
    *,
    residual: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """FP32 RMS normalization with an FP32 scale and an optional residual add.

    `scale` already holds `1 + weight` for the centered norms, in FP32, so the
    multiplier keeps the reference's precision instead of a BF16 round trip.
    """

    width = hidden.shape[-1]
    flat = hidden.reshape(-1, width)
    if out is None:
        out = torch.empty_like(flat)
    flat_out = out.reshape(-1, width)
    flat_res = None if residual is None else residual.reshape(-1, width)
    block = triton.next_power_of_2(width)
    _rms_norm_kernel[(flat.shape[0],)](
        flat,
        scale,
        flat_res,
        flat_out,
        flat.stride(0),
        0 if flat_res is None else flat_res.stride(0),
        flat_out.stride(0),
        width,
        eps,
        HAS_SCALE=scale is not None,
        HAS_RES=flat_res is not None,
        BLOCK=block,
        num_warps=8 if block >= 4096 else 4,
    )
    return out


@triton.jit
def _attention_prologue_kernel(
    PACKED,
    POSITIONS,
    PAGES,
    OFFSETS,
    COS,
    SIN,
    Q_OUT,
    K_CACHE,
    V_CACHE,
    packed_row_stride,
    k_offset,
    v_offset,
    page_stride,
    token_stride,
    num_q_heads: tl.constexpr,
    eps,
    q_scale,
    ROPE: tl.constexpr,
    HALF: tl.constexpr,
):
    """Normalize Q/K, scale Q, apply RoPE, and append K/V to the paged cache."""

    token = tl.program_id(0)
    head = tl.program_id(1)
    lanes = tl.arange(0, HALF)
    is_query = head < num_q_heads
    kv_head = head - num_q_heads
    base = PACKED + token * packed_row_stride
    if is_query:
        source = base + head * (2 * HALF)
    else:
        source = base + k_offset + kv_head * (2 * HALF)
    low = tl.load(source + lanes).to(tl.float32)
    high = tl.load(source + HALF + lanes).to(tl.float32)

    squares = tl.sum(low * low, axis=0) + tl.sum(high * high, axis=0)
    inverse = tl.math.rsqrt(squares / (2 * HALF) + eps)
    # Match the reference: round the scaleless norm, then scale the query.
    low = (low * inverse).to(tl.bfloat16).to(tl.float32)
    high = (high * inverse).to(tl.bfloat16).to(tl.float32)
    if is_query:
        low = (low * q_scale).to(tl.bfloat16).to(tl.float32)
        high = (high * q_scale).to(tl.bfloat16).to(tl.float32)

    if ROPE:
        position = tl.load(POSITIONS + token)
        cos = tl.load(COS + position * HALF + lanes).to(tl.float32)
        sin = tl.load(SIN + position * HALF + lanes).to(tl.float32)
        low, high = low * cos - high * sin, high * cos + low * sin

    if is_query:
        destination = Q_OUT + (token * num_q_heads + head) * (2 * HALF)
        tl.store(destination + lanes, low.to(tl.bfloat16))
        tl.store(destination + HALF + lanes, high.to(tl.bfloat16))
    else:
        row = (
            tl.load(PAGES + token).to(tl.int64) * page_stride
            + tl.load(OFFSETS + token).to(tl.int64) * token_stride
            + kv_head * (2 * HALF)
        )
        tl.store(K_CACHE + row + lanes, low.to(tl.bfloat16))
        tl.store(K_CACHE + row + HALF + lanes, high.to(tl.bfloat16))
        value_source = base + v_offset + kv_head * (2 * HALF)
        tl.store(V_CACHE + row + lanes, tl.load(value_source + lanes))
        tl.store(V_CACHE + row + HALF + lanes, tl.load(value_source + HALF + lanes))


def attention_prologue(
    packed: Tensor,
    positions: Tensor,
    pages: Tensor,
    offsets: Tensor,
    cos: Tensor | None,
    sin: Tensor | None,
    query_out: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> None:
    """Run the fused QK-norm/RoPE/cache-append prologue for one layer.

    `key_cache` and `value_cache` are this layer's `[pages, block, heads, dim]`
    views of the shared paged arena, so their first two strides address the
    destination directly without a separate scatter kernel.
    """

    tokens = packed.shape[0]
    if not tokens:
        return
    _attention_prologue_kernel[(tokens, num_q_heads + num_kv_heads)](
        packed,
        positions,
        pages,
        offsets,
        cos,
        sin,
        query_out,
        key_cache,
        value_cache,
        packed.stride(0),
        num_q_heads * head_dim,
        (num_q_heads + num_kv_heads) * head_dim,
        key_cache.stride(0),
        key_cache.stride(1),
        num_q_heads=num_q_heads,
        eps=eps,
        q_scale=q_scale,
        ROPE=cos is not None,
        HALF=head_dim // 2,
        num_warps=2,
    )


@triton.jit
def _sigmoid_gate_kernel(
    ATTENTION,
    PACKED,
    OUT,
    attention_row_stride,
    packed_row_stride,
    out_row_stride,
    gate_offset,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    attention = tl.load(
        ATTENTION + row * attention_row_stride + cols, mask=mask, other=0.0
    ).to(tl.float32)
    gate = tl.load(
        PACKED + row * packed_row_stride + gate_offset + cols, mask=mask, other=0.0
    ).to(tl.float32)
    gated = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    tl.store(
        OUT + row * out_row_stride + cols, (attention * gated).to(tl.bfloat16), mask=mask
    )


def sigmoid_gate(
    attention: Tensor, packed: Tensor, gate_offset: int, out: Tensor
) -> Tensor:
    """Apply Muse's sigmoid output gate to the attention result."""

    rows, width = attention.shape
    if not rows:
        return out
    block = 1024
    _sigmoid_gate_kernel[(rows, triton.cdiv(width, block))](
        attention,
        packed,
        out,
        attention.stride(0),
        packed.stride(0),
        out.stride(0),
        gate_offset,
        width,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _swiglu_kernel(
    PACKED, OUT, packed_row_stride, out_row_stride, width, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = PACKED + row * packed_row_stride
    gate = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + width + cols, mask=mask, other=0.0).to(tl.float32)
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(
        OUT + row * out_row_stride + cols, (activated * up).to(tl.bfloat16), mask=mask
    )


def swiglu(packed: Tensor, out: Tensor) -> Tensor:
    """Compute `silu(gate) * up` from one packed projection, in one pass."""

    rows = packed.shape[0]
    width = out.shape[1]
    if not rows:
        return out
    block = 1024
    _swiglu_kernel[(rows, triton.cdiv(width, block))](
        packed, out, packed.stride(0), out.stride(0), width, BLOCK=block, num_warps=4
    )
    return out


@triton.jit
def _softcap_kernel(LOGITS, width, multiplier, cap, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    address = LOGITS + row * width + cols
    value = tl.load(address, mask=mask, other=0.0).to(tl.float32)
    capped = tl.extra.cuda.libdevice.tanh(value * multiplier / cap) * cap
    tl.store(address, capped.to(tl.bfloat16), mask=mask)


def softcap_(logits: Tensor, multiplier: float, cap: float) -> Tensor:
    """Apply `cap * tanh(logits * multiplier / cap)` in place.

    Every step is monotonic, so this cannot reorder greedy candidates; it keeps
    reported logits and logprobs on the reference's scale.
    """

    flat = logits.reshape(-1, logits.shape[-1])
    rows, width = flat.shape
    if not rows:
        return logits
    block = 2048
    _softcap_kernel[(rows, triton.cdiv(width, block))](
        flat, width, multiplier, cap, BLOCK=block, num_warps=8
    )
    return logits


def rope_tables(
    max_positions: int, head_dim: int, theta: float, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Build the reference's BF16 cos/sin halves for `head_dim` rotary pairs."""

    inverse = 1.0 / (
        theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    angles = torch.arange(max_positions, dtype=torch.float32, device=device)[:, None]
    angles = angles * inverse[None, :]
    return angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)


__all__ = [
    "attention_prologue",
    "rms_norm",
    "rope_tables",
    "sigmoid_gate",
    "softcap_",
    "swiglu",
]
