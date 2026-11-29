"""Per-sequence DFlash context and the draft half of one speculative step.

The drafter conditions on the target's hidden states at `target_layer_ids` for
every token the target has already committed. Those states enter the drafter
only through each layer's K/V projection of one shared, projected context, so a
committed token's contribution is a pure function of its own hidden states and
position. This module computes it once per token and caches it.

The cache is a per-sequence ring of the most recent `context_tokens` positions.
Attention is permutation invariant over keys and RoPE is applied before the
write, so the ring needs no rotation: a validity mask over the stored absolute
positions selects the right keys wherever they sit.

Nothing here can change what the server emits. The runner accepts a draft only
where it matches the target's own greedy token, so a cold, evicted or truncated
context lowers the acceptance rate and nothing more.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from muse.drafter import DrafterConfig, MuseDFlashDrafter, rms_norm

if TYPE_CHECKING:
    import numpy.typing as npt


class SlotTable:
    """Maps live sequence IDs onto a fixed set of context rows."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("slot capacity must be positive")
        self.capacity = capacity
        self._slots: dict[int, int] = {}
        self._free: list[int] = list(reversed(range(capacity)))
        self._clock = 0
        self._used: dict[int, int] = {}

    def assign(
        self, sequence_ids: "npt.NDArray[np.integer]"
    ) -> tuple["npt.NDArray[np.int64]", list[int]]:
        """Return a row per sequence, plus the rows that must be cleared.

        A sequence that has not been seen takes a free row, evicting the
        least recently used row when none is free. Eviction is safe: the
        evicted row's context is only a draft hint.
        """

        rows = np.empty(len(sequence_ids), dtype=np.int64)
        fresh: list[int] = []
        for index, raw in enumerate(sequence_ids):
            key = int(raw)
            slot = self._slots.get(key)
            if slot is None:
                if self._free:
                    slot = self._free.pop()
                else:
                    victim = min(self._used, key=lambda item: self._used[item])
                    slot = self._slots.pop(victim)
                    del self._used[victim]
                self._slots[key] = slot
                fresh.append(slot)
            self._clock += 1
            self._used[key] = self._clock
            rows[index] = slot
        return rows, fresh

    def release(self, sequence_ids: "npt.NDArray[np.integer]") -> list[int]:
        """Return rows whose sequences have finished to the free list."""

        released: list[int] = []
        for raw in sequence_ids:
            key = int(raw)
            slot = self._slots.pop(key, None)
            if slot is not None:
                self._used.pop(key, None)
                self._free.append(slot)
                released.append(slot)
        return released


class DFlashContext:
    """Cached per-layer context K/V for the drafter, one ring per sequence."""

    def __init__(
        self,
        drafter: MuseDFlashDrafter,
        config: DrafterConfig,
        *,
        device: torch.device,
        slots: int,
        context_tokens: int,
    ) -> None:
        if context_tokens <= 0:
            raise ValueError("context_tokens must be positive")
        self.config = config
        self.device = device
        self.slots = slots
        # The drafter slides over `sliding_window` keys, so a longer ring could
        # never be read. Shorter rings trade draft quality for cache bytes.
        self.capacity = min(context_tokens, config.sliding_window)
        self._drafter = drafter
        layers = config.num_hidden_layers
        shape = (
            layers,
            slots,
            self.capacity,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.keys = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.values = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        # Absolute position held by each ring entry; -1 marks an empty entry.
        self.positions = torch.full(
            (slots, self.capacity), -1, dtype=torch.int32, device=device
        )
        self.table = SlotTable(slots)
        self._key_norms = torch.stack(
            [
                cast(Tensor, layer.self_attn.k_norm.weight)
                for layer in drafter.layers
            ]
        ).view(layers, 1, 1, config.head_dim)

    @staticmethod
    def plan_bytes(
        config: DrafterConfig, *, slots: int, context_tokens: int
    ) -> int:
        """Bytes the context ring will occupy, before anything is allocated."""

        capacity = min(context_tokens, config.sliding_window)
        entries = (
            config.num_hidden_layers
            * slots
            * capacity
            * config.num_key_value_heads
            * config.head_dim
        )
        return 2 * entries * torch.bfloat16.itemsize + (
            slots * capacity * torch.int32.itemsize
        )

    @property
    def allocation_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.keys, self.values, self.positions)
        )

    def clear(self, slots: list[int] | None = None) -> None:
        """Forget stored context, for fresh rows or a cache reset."""

        if slots is None:
            self.positions.fill_(-1)
            return
        if slots:
            index = torch.as_tensor(slots, dtype=torch.int64, device=self.device)
            self.positions.index_fill_(0, index, -1)

    def store(
        self,
        hidden: Tensor,
        positions: Tensor,
        slots: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> None:
        """Project and cache one batch of committed target hidden states.

        `hidden` holds the target's `target_layer_ids` states concatenated on
        the last axis, one row per committed token.
        """

        config = self.config
        drafter = self._drafter
        packed = drafter.context_proj
        if packed is None:
            raise RuntimeError("drafter context projections must be packed")
        tokens = hidden.shape[0]
        if tokens == 0:
            return
        projected = drafter.encoder(hidden)
        layers = config.num_hidden_layers
        heads = config.num_key_value_heads
        # [tokens, layers, 2, kv heads, head dim]: every layer's K and V.
        parts = packed(projected).view(tokens, layers, 2, heads, config.head_dim)
        keys = rms_norm(
            parts[:, :, 0].transpose(0, 1),
            self._key_norms,
            config.rms_norm_eps,
        )
        keys = apply_rope(keys, cos[None, :, None, :], sin[None, :, None, :])
        values = parts[:, :, 1].transpose(0, 1)
        ring = (positions % self.capacity).to(torch.int64)
        for layer in range(layers):
            self.keys[layer].index_put_((slots, ring), keys[layer])
            self.values[layer].index_put_((slots, ring), values[layer])
        self.positions.index_put_((slots, ring), positions.to(torch.int32))

    def read(self, slots: Tensor, length: int, layer: int) -> tuple[Tensor, Tensor]:
        """Per-layer context keys and values for the rows in `slots`.

        The ring prefix is sliced *before* the row gather, so a step moves only
        the bytes it will attend over instead of every row's full capacity.
        """

        return (
            self.keys[layer][:, :length].index_select(0, slots),
            self.values[layer][:, :length].index_select(0, slots),
        )

    def validity(self, slots: Tensor, anchors: Tensor, length: int) -> Tensor:
        """Mask the ring entries every window query may read.

        Entries outside the window every query shares, entries at or after the
        anchor (whose target hidden states do not exist yet) and empty entries
        are all masked out. Using one shared window rather than a per-query one
        can only drop keys at the far edge for the oldest query, which costs
        draft quality and never a served token.
        """

        config = self.config
        stored = self.positions[:, :length].index_select(0, slots)
        anchor = anchors.view(-1, 1)
        # The newest query sits at `anchor + block_size - 1` and attends back
        # `sliding_window - 1` keys, so the window every query shares starts
        # at `anchor - (sliding_window - block_size)`.
        lowest = anchor - (config.sliding_window - config.block_size)
        return (stored >= lowest) & (stored >= 0) & (stored < anchor)


def apply_rope(hidden: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the halves of `hidden` in place of the reference's `rotate_half`."""

    half = hidden.shape[-1] // 2
    left, right = hidden[..., :half], hidden[..., half:]
    return torch.cat(
        (left * cos - right * sin, right * cos + left * sin), dim=-1
    )


class BlockDrafter:
    """One DFlash forward pass: a block of candidate tokens per sequence."""

    def __init__(
        self,
        drafter: MuseDFlashDrafter,
        config: DrafterConfig,
        context: DFlashContext,
        *,
        cos: Tensor,
        sin: Tensor,
        embed: object,
        logits: object,
    ) -> None:
        self.model = drafter
        self.config = config
        self.context = context
        self._cos = cos
        self._sin = sin
        self._embed = embed
        self._logits = logits
        self._mask_block: Tensor | None = None

    def mask_embeddings(self, rows: int) -> Tensor:
        """Embedded mask tokens for the slots the drafter denoises."""

        if self._mask_block is None:
            ids = torch.full(
                (self.config.draft_tokens,),
                self.config.mask_token_id,
                dtype=torch.int64,
                device=self._cos.device,
            )
            self._mask_block = cast(Tensor, self._embed(ids)).unsqueeze(0)
        return self._mask_block.expand(rows, -1, -1)

    def draft(
        self,
        anchor_ids: Tensor,
        anchors: Tensor,
        slots: Tensor,
        context_length: int,
    ) -> Tensor:
        """Propose `draft_tokens` continuations for every row.

        `anchor_ids` are the last accepted tokens, which the target has not
        processed yet, and `anchors` are their absolute positions.
        `context_length` is the host-known ring prefix that can hold any of
        this batch's context, so the step needs no device synchronization.
        """

        config = self.config
        rows = anchor_ids.shape[0]
        block = config.block_size
        anchor_embeds = cast(Tensor, self._embed(anchor_ids)).unsqueeze(1)
        hidden = torch.cat(
            (anchor_embeds, self.mask_embeddings(rows)), dim=1
        )
        positions = anchors.view(-1, 1) + torch.arange(
            block, dtype=anchors.dtype, device=anchors.device
        )
        cos = self._cos[positions].unsqueeze(2)
        sin = self._sin[positions].unsqueeze(2)

        length = max(1, min(context_length, self.context.capacity))
        valid = self.context.validity(slots, anchors, length)
        mask = torch.cat(
            (
                valid,
                torch.ones((rows, block), dtype=torch.bool, device=valid.device),
            ),
            dim=1,
        ).view(rows, 1, 1, length + block)

        heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        dim = config.head_dim
        for index, layer in enumerate(self.model.layers):
            attention = layer.self_attn
            normed = layer.input_layernorm(hidden)
            query = attention.q_norm(
                attention.q_proj(normed).view(rows, block, heads, dim)
            )
            key = attention.k_norm(
                attention.k_proj(normed).view(rows, block, kv_heads, dim)
            )
            query = apply_rope(query, cos, sin).transpose(1, 2)
            key = apply_rope(key, cos, sin).transpose(1, 2)
            value = (
                attention.v_proj(normed)
                .view(rows, block, kv_heads, dim)
                .transpose(1, 2)
            )
            context_keys, context_values = self.context.read(slots, length, index)
            attended = F.scaled_dot_product_attention(
                query,
                torch.cat((context_keys.transpose(1, 2), key), dim=2),
                torch.cat((context_values.transpose(1, 2), value), dim=2),
                attn_mask=mask,
                enable_gqa=True,
            )
            hidden = hidden + attention.o_proj(
                attended.transpose(1, 2).reshape(rows, block, heads * dim)
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        denoised = self.model.norm(hidden)[:, 1:]
        scores = cast(Tensor, self._logits(denoised.reshape(-1, config.hidden_size)))
        return scores.argmax(dim=-1).view(rows, config.draft_tokens)


__all__ = ["BlockDrafter", "DFlashContext", "SlotTable", "apply_rope"]
