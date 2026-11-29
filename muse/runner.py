"""Muse Glimmer 30B BF16 CUDA runner for one H100.

Resin owns admission, batching, the paged cache and request lifetime. This
runner translates each frozen `BatchPlan` into FlashInfer paged-attention
metadata, runs the 52-layer text forward pass, and returns sampled tokens.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from muse.checkpoint import load_model, model_memory_bytes
from muse.config import SLIDING_ATTENTION, MuseConfig
from muse.drafter import load_drafter
from muse.kernels import attention_prologue, rope_tables, sigmoid_gate
from muse.plan import (
    DEFAULT_MAX_BATCH_TOKENS,
    PAGE_SIZE,
    PREFILL_CHUNK_SIZE,
    PagedAttentionPlan,
    PagedBatchPlan,
    build_paged_batch_plan,
    expand_decode_batch,
    trim_window,
    window_retention_tokens,
)
from muse.speculate import BlockDrafter, DFlashContext
from resin import (
    BatchPhase,
    CacheGroupLayout,
    CacheLayout,
    CacheRetention,
    RunnerConfig,
)
from resin.backend.capacity import CacheCapacityPlan, plan_cache_capacity
from resin.backend.cuda.failures import GraphInputError
from resin.backend.cuda.graphs import (
    CudaGraphMode,
    CudaGraphStep,
    GraphShape,
    resolve_decode_graph_shapes,
)
from resin.backend.cuda.metrics import observe_execution
from resin.backend.cuda.runner import (
    CudaRunner,
    capture_sampling_inputs,
    pad_sampling_inputs,
)
from resin.backend.cuda.scoring import format_output, prompt_scores
from resin.backend.resources import CachePoolBinding
from resin.backend.sampling import token_output
from resin.backend.speculative import SpeculativeStats
from resin.backend.torch import use_default_dtype

if TYPE_CHECKING:
    import numpy.typing as npt

    from resin import BatchPlan, ForwardOutput

GRAPH_WORKSPACE_BYTES = 128 * 1024 * 1024
PREFILL_WORKSPACE_BYTES_PER_ELEMENT = 16
DEFAULT_MAX_NUM_SEQS = 64
DEFAULT_CONTEXT_LENGTH = 32768
# Drafter context cached per sequence. The drafter slides over 2048 keys, but
# every cached token costs 20 KiB of KV-pool budget per sequence, and the
# development prompts are far shorter than the window, so the ring keeps the
# most recent 1024 positions by default. A shorter ring only lowers the
# acceptance rate on long prompts; it cannot change a served token.
DRAFTER_CONTEXT_TOKENS = 1024


def plan_kv_capacity(
    total_memory_bytes: int,
    free_memory_bytes: int,
    static_memory_fraction: float,
    config: MuseConfig,
    *,
    workspace_bytes: int,
) -> CacheCapacityPlan:
    """Size the slab pool from the memory left after the weights are resident.

    One slab holds a 64-token page of every sliding layer's K and V. The same
    bytes alias `history_blocks_per_parent` full-attention pages, so the two
    groups draw from one fungible pool.
    """

    bytes_per_parent = (
        2
        * config.local_layer_count
        * PAGE_SIZE
        * config.num_key_value_heads
        * config.head_dim
        * torch.bfloat16.itemsize
    )
    return plan_cache_capacity(
        total_memory_bytes,
        free_memory_bytes,
        static_memory_fraction,
        bytes_per_parent,
        overhead_bytes=workspace_bytes,
    )


class MuseKvArena:
    """One BF16 slab pool viewed as sliding-window and full-attention pages."""

    def __init__(
        self, device: torch.device, config: MuseConfig, parent_capacity: int
    ) -> None:
        self.dtype = torch.bfloat16
        self.parent_capacity = parent_capacity
        heads, dim = config.num_key_value_heads, config.head_dim
        physical = parent_capacity + 1
        local_shape = (physical, 2, config.local_layer_count, PAGE_SIZE, heads, dim)
        self.storage = torch.zeros(local_shape, dtype=self.dtype, device=device)
        local = self.storage.permute(1, 2, 0, 3, 4, 5)
        self.local_keys, self.local_values = local[0], local[1]

        self.packing = config.history_blocks_per_parent
        global_shape = (
            physical * self.packing,
            2,
            config.global_layer_count,
            PAGE_SIZE,
            heads,
            dim,
        )
        full = self.storage.view(global_shape).permute(1, 2, 0, 3, 4, 5)
        self.global_keys, self.global_values = full[0], full[1]

    @property
    def allocation_bytes(self) -> int:
        return self.storage.numel() * self.storage.element_size()

    def layer_views(self, layer: Any) -> tuple[Tensor, Tensor]:
        if layer.is_local:
            return (
                self.local_keys[layer.cache_slot],
                self.local_values[layer.cache_slot],
            )
        return self.global_keys[layer.cache_slot], self.global_values[layer.cache_slot]


@dataclass(frozen=True, slots=True)
class DevicePagedPlan:
    """Device-resident FlashInfer metadata for one cache group."""

    qo_indptr: Tensor
    kv_indptr: Tensor
    page_indices: Tensor
    last_page_lengths: Tensor
    append_pages: Tensor
    append_offsets: Tensor

    def graph_inputs(self, prefix: str) -> dict[str, Tensor]:
        inputs = {
            f"{prefix}_kv_indptr": self.kv_indptr,
            f"{prefix}_page_indices": self.page_indices,
            f"{prefix}_last_page_lengths": self.last_page_lengths,
        }
        if self.append_pages.numel():
            inputs[f"{prefix}_append_pages"] = self.append_pages
            inputs[f"{prefix}_append_offsets"] = self.append_offsets
        return inputs


class MuseGlimmerCudaRunner(CudaRunner):
    """Paged BF16 forward pass with graphed decode for Muse Glimmer 30B."""

    page_size = PAGE_SIZE

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device,
        revision: str | None = None,
        prefill_chunk_size: int = PREFILL_CHUNK_SIZE,
        max_batch_tokens: int | None = DEFAULT_MAX_BATCH_TOKENS,
        max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
        context_length: int = DEFAULT_CONTEXT_LENGTH,
        cache_parent_capacity: int | None = None,
        static_memory_fraction: float = 0.93,
        cuda_graph_prefill: str = "disabled",
        cuda_graph_decode: str = "full",
        cuda_graph_decode_shapes: object | None = None,
        speculative_draft_tokens: int = 0,
        drafter: str | Path | None = None,
        drafter_revision: str | None = None,
        drafter_context_tokens: int = DRAFTER_CONTEXT_TOKENS,
    ) -> None:
        for name, value in (
            ("prefill_chunk_size", prefill_chunk_size),
            ("max_num_seqs", max_num_seqs),
            ("context_length", context_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if prefill_chunk_size % PAGE_SIZE:
            raise ValueError(f"prefill_chunk_size must be a multiple of {PAGE_SIZE}")
        batch_tokens = (
            prefill_chunk_size
            if max_batch_tokens is None
            else max(max_batch_tokens, prefill_chunk_size)
        )
        if (
            isinstance(batch_tokens, bool)
            or not isinstance(batch_tokens, int)
            or batch_tokens < prefill_chunk_size
        ):
            raise ValueError("max_batch_tokens must be at least prefill_chunk_size")
        if speculative_draft_tokens and drafter is None:
            raise ValueError("speculative decoding requires a drafter checkpoint")
        if drafter is not None and not speculative_draft_tokens:
            raise ValueError("a drafter requires a positive speculative token count")
        if speculative_draft_tokens:
            # Verification runs 'anchor + drafts' query rows per sequence
            # through the ragged prefill path, which the decode graphs do not
            # cover. Graphed single-token decode would need a second capture
            # catalog that also exports drafter context, so this build serves
            # the speculative configuration eagerly.
            cuda_graph_decode = "disabled"
        super().__init__(
            device=device,
            label="Muse Glimmer",
            kv_cache_dtype="bfloat16",
            cuda_graph_prefill=cuda_graph_prefill,
            cuda_graph_decode=cuda_graph_decode,
        )
        self.prefill_chunk_size = prefill_chunk_size
        # A prefill batch may carry several requests' chunks. Keeping the
        # per-request chunk small lets a short arrival share a batch with a long
        # prompt instead of waiting for it, while the wider batch budget keeps
        # the projections in their efficient GEMM regime.
        self.max_batch_tokens = batch_tokens
        self.max_num_seqs = max_num_seqs
        self.speculative_draft_tokens = speculative_draft_tokens
        self._speculation = SpeculativeStats(speculative_draft_tokens)

        self.checkpoint_path = Path(checkpoint)
        self._model, self.config, self.raw_config = load_model(
            self.checkpoint_path, device=self.device, revision=revision
        )
        self.checkpoint_path = self._model_root(self.checkpoint_path, revision)
        self._drafter = None
        self.drafter_config = None
        self.drafter_path: Path | None = None
        self.raw_drafter_config: dict[str, Any] | None = None
        if drafter is not None:
            self._drafter, self.drafter_config, self.raw_drafter_config = load_drafter(
                drafter, device=self.device, revision=drafter_revision
            )
            self.drafter_path = self._model_root(Path(drafter), drafter_revision)
            if self.drafter_config.draft_tokens != speculative_draft_tokens:
                raise ValueError(
                    "the pinned drafter block holds "
                    f"{self.drafter_config.draft_tokens} draft slots, but "
                    f"{speculative_draft_tokens} were requested"
                )
            for name, mine, theirs in (
                ("hidden_size", self.config.hidden_size, self.drafter_config.hidden_size),
                ("head_dim", self.config.head_dim, self.drafter_config.head_dim),
            ):
                if mine != theirs:
                    raise ValueError(f"drafter {name} {theirs} does not match {mine}")
        self.sliding_window = self.config.sliding_window
        self.context_length = min(context_length, self.config.max_position_embeddings)
        self.window_retention_tokens = window_retention_tokens(
            prefill_chunk_size, self.sliding_window
        )
        # Decode reads only the logical window, so its page table is trimmed to
        # the window plus the partial page that holds the newest token.
        self.local_graph_page_capacity = (
            self.sliding_window + 2 * PAGE_SIZE - 1
        ) // PAGE_SIZE + 1

        self._cos, self._sin = rope_tables(
            self.context_length, self.config.head_dim, self.config.rope_theta, self.device
        )
        self._configure_parallel_graphs(self._model, None)

        # Verification scores `draft tokens + 1` rows per sequence, so the
        # logit staging and the drafter's own context ring both come out of
        # the static budget before the KV pool is sized.
        width = self.speculative_draft_tokens + 1
        self.drafter_context_bytes = (
            0
            if self.drafter_config is None
            else DFlashContext.plan_bytes(
                self.drafter_config,
                slots=self.max_num_seqs,
                context_tokens=drafter_context_tokens,
            )
        )
        workspace_bytes = (
            2 * GRAPH_WORKSPACE_BYTES
            + self._prefill_workspace_bytes()
            + self.config.vocab_size
            * max(self.max_num_seqs, 1)
            * width
            * torch.bfloat16.itemsize
            * 2
            + self.drafter_context_bytes
        )
        torch.cuda.synchronize(self.device)
        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        capacity_plan = plan_kv_capacity(
            total_memory,
            free_memory,
            static_memory_fraction,
            self.config,
            workspace_bytes=workspace_bytes,
        )
        capacity = capacity_plan.parent_capacity
        if cache_parent_capacity is not None:
            if (
                isinstance(cache_parent_capacity, bool)
                or not isinstance(cache_parent_capacity, int)
                or cache_parent_capacity <= 0
            ):
                raise ValueError("cache_parent_capacity must be a positive integer")
            capacity = min(capacity, cache_parent_capacity)
        self.cache_parent_capacity = capacity
        self.cache_capacity_plan = replace(
            capacity_plan,
            parent_capacity=capacity,
            allocation_bytes=(capacity + 1) * capacity_plan.bytes_per_parent,
        )

        history_pages = (self.context_length + PAGE_SIZE - 1) // PAGE_SIZE
        decode_shapes = resolve_decode_graph_shapes(
            cuda_graph_decode_shapes,
            policy=self.cuda_graph_decode,
            width=min(history_pages, capacity * self.config.history_blocks_per_parent),
            speculative=bool(speculative_draft_tokens),
            max_batch_size=self.max_num_seqs,
        )
        if any(batch > self.max_num_seqs for batch, _ in decode_shapes):
            raise ValueError("decode graph batch capacity exceeds max_num_seqs")
        self._configure_cuda_graphs(
            {
                "decode": CudaGraphMode(
                    decode_shapes,
                    self._new_decode_graph_step,
                    self._graph_capture_inputs,
                )
            }
        )

        self.cache_layout = CacheLayout(
            parent_capacity=capacity,
            groups=[
                CacheGroupLayout(
                    PAGE_SIZE,
                    blocks_per_slab=self.config.history_blocks_per_parent,
                ),
                CacheGroupLayout(
                    PAGE_SIZE,
                    retention=CacheRetention.WINDOW,
                    window_tokens=self.window_retention_tokens,
                    read_window_tokens=self.sliding_window,
                ),
            ],
        )
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.max_batch_tokens,
            prefill_chunk_size=prefill_chunk_size,
            continuation_prefill=True,
            max_accepted_per_step=speculative_draft_tokens + 1,
            cache_layout=self.cache_layout,
        )
        self._configure_cache_binding(
            CachePoolBinding(self.cache_layout, resource="Muse Glimmer KV")
        )
        self._cache = MuseKvArena(self.device, self.config, capacity)
        self._graph_attention: dict[GraphShape, tuple[Any, Any]] = {}
        self._graph_logits: dict[GraphShape, Tensor] = {}
        self._graph_workspaces = tuple(
            torch.zeros(GRAPH_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)
            for _ in range(2)
        )
        self._query_buffers: dict[int, Tensor] = {}
        self._build_attention_wrappers()
        self._prefill_feed_forward = self._configure_feed_forward_graphs()

        # Drafter state last: the context ring is already reserved above, and
        # the export layers are the hidden states the drafter conditions on.
        self._export_layers: tuple[int, ...] = ()
        self._context: DFlashContext | None = None
        self._block_drafter: BlockDrafter | None = None
        if self._drafter is not None and self.drafter_config is not None:
            exported = tuple(self.drafter_config.target_layer_ids)
            if any(
                index < 0 or index >= self.config.num_hidden_layers
                for index in exported
            ):
                raise ValueError("drafter target_layer_ids fall outside the target")
            # `target_layer_ids` are 0-based target layer indices, and the
            # drafter reads the *unnormalized* embedding rows. Both readings
            # were ambiguous from the checkpoint alone and were settled by
            # measuring acceptance over all four combinations on one loaded
            # model; see `results/speculation-conditioning.json`. The losing
            # readings cost two thirds of the acceptance rate and no
            # correctness: every variant reproduced the target-only tokens.
            self._export_layers = exported
            self._context = DFlashContext(
                self._drafter,
                self.drafter_config,
                device=self.device,
                slots=self.max_num_seqs,
                context_tokens=drafter_context_tokens,
            )
            self._block_drafter = BlockDrafter(
                self._drafter,
                self.drafter_config,
                self._context,
                cos=self._cos,
                sin=self._sin,
                embed=self._model.language_model.embed_tokens.raw,
                logits=self._model.logits,
            )

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _model_root(path: Path, revision: str | None) -> Path:
        from muse.checkpoint import resolve_checkpoint

        return resolve_checkpoint(path, revision)

    def _prefill_workspace_bytes(self) -> int:
        return (
            self.max_batch_tokens
            * self.config.num_attention_heads
            * self.config.head_dim
            * PREFILL_WORKSPACE_BYTES_PER_ELEMENT
        )

    def _build_attention_wrappers(self) -> None:
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        size = self._prefill_workspace_bytes()
        self._workspaces = tuple(
            torch.zeros(size, dtype=torch.uint8, device=self.device) for _ in range(2)
        )
        self._local_prefill = BatchPrefillWithPagedKVCacheWrapper(
            self._workspaces[0], "NHD", backend="auto"
        )
        self._global_prefill = BatchPrefillWithPagedKVCacheWrapper(
            self._workspaces[1], "NHD", backend="auto"
        )
        self._local_decode = BatchDecodeWithPagedKVCacheWrapper(
            self._workspaces[0], "NHD", backend="auto"
        )
        self._global_decode = BatchDecodeWithPagedKVCacheWrapper(
            self._workspaces[1], "NHD", backend="auto"
        )

    def _configure_feed_forward_graphs(self):
        return self._configure_prefill_graphs(
            tuple(
                lambda hidden, _ids, layer=layer: self._feed_forward(layer, hidden)
                for layer in self._model.language_model.layers
            ),
            hidden_size=self.config.hidden_size,
            max_tokens=self.max_batch_tokens,
        )

    @property
    def model(self):
        return self._model

    @property
    def model_memory_bytes(self) -> int:
        return model_memory_bytes(self._model)

    @property
    def speculative_stats(self) -> dict[str, int | float]:
        return self._speculation.snapshot(include_draft_tokens=True)

    def _query_buffer(self, tokens: int) -> Tensor:
        """Reuse one query staging buffer per token count, including in graphs."""

        buffer = self._query_buffers.get(tokens)
        if buffer is None:
            buffer = torch.empty(
                (tokens, self.config.num_attention_heads, self.config.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._query_buffers[tokens] = buffer
        return buffer

    # ---------------------------------------------------------------- forward

    def _device_plan(self, plan: PagedAttentionPlan) -> DevicePagedPlan:
        def tensor(values, dtype):
            return torch.as_tensor(values, dtype=dtype, device=self.device)

        slots = tensor(plan.append_slots, torch.int64)
        return DevicePagedPlan(
            qo_indptr=tensor(plan.qo_indptr, torch.int32),
            kv_indptr=tensor(plan.kv_indptr, torch.int32),
            page_indices=tensor(plan.page_indices, torch.int32),
            last_page_lengths=tensor(plan.last_page_lengths, torch.int32),
            append_pages=torch.div(slots, PAGE_SIZE, rounding_mode="floor"),
            append_offsets=slots.remainder(PAGE_SIZE),
        )

    def _plan_pair(self, wrappers, local, full, *, queries=(None, None)) -> None:
        config = self.config
        for is_local, wrapper, plan, query in zip(
            (True, False), wrappers, (local, full), queries, strict=True
        ):
            kv = (plan.kv_indptr, plan.page_indices, plan.last_page_lengths)
            wrapper.plan(
                *((query, *kv) if query is not None else kv),
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                PAGE_SIZE,
                window_left=self.sliding_window - 1 if is_local else -1,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
                o_data_type=torch.bfloat16,
                sm_scale=config.attention_scale,
                pos_encoding_mode="NONE",
                **({"causal": True} if query is not None else {}),
            )

    def _plan_attention(self, batch: PagedBatchPlan, local, full):
        prefill = batch.phase == BatchPhase.PREFILL
        wrappers = (
            (self._local_prefill, self._global_prefill)
            if prefill
            else (self._local_decode, self._global_decode)
        )
        self._plan_pair(
            wrappers,
            local,
            full,
            queries=(local.qo_indptr, full.qo_indptr) if prefill else (None, None),
        )
        return wrappers

    def _run_transformer(
        self,
        hidden: Tensor,
        positions: Tensor,
        local: DevicePagedPlan,
        full: DevicePagedPlan,
        local_wrapper: Any,
        global_wrapper: Any,
        export: list[Tensor] | None = None,
    ) -> Tensor:
        config = self.config
        tokens = hidden.shape[0]
        query = self._query_buffer(tokens)
        heads = config.num_attention_heads * config.head_dim
        for index, layer in enumerate(self._model.language_model.layers):
            attention = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            packed = attention.project(normalized)
            keys, values = self._cache.layer_views(attention)
            group = local if attention.is_local else full
            rotary = (
                (self._cos, self._sin)
                if attention.layer_type == SLIDING_ATTENTION
                else (None, None)
            )
            attention_prologue(
                packed,
                positions,
                group.append_pages,
                group.append_offsets,
                *rotary,
                query,
                keys,
                values,
                num_q_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                eps=config.rms_norm_eps,
                q_scale=config.qk_scale_factor,
            )
            wrapper = local_wrapper if attention.is_local else global_wrapper
            attended = wrapper.run(query, (keys, values))
            gated = sigmoid_gate(
                attended.view(tokens, heads),
                packed,
                attention.gate_offset,
                torch.empty(
                    (tokens, heads), dtype=torch.bfloat16, device=self.device
                ),
            )
            hidden = layer.post_attention_layernorm(
                attention.o_proj(gated), residual=hidden
            )
            hidden = self._prefill_feed_forward[index](hidden)
            if export is not None and index in self._export_layers:
                # Each block returns a fresh tensor, so keeping the reference
                # costs nothing and copies nothing.
                export.append(hidden)
        return self._model.language_model.norm(hidden)

    @staticmethod
    def _feed_forward(layer, hidden: Tensor) -> Tensor:
        normalized = layer.pre_feedforward_layernorm(hidden)
        return layer.post_feedforward_layernorm(layer.mlp(normalized), residual=hidden)

    def _eager_transformer(
        self,
        native: BatchPlan,
        batch: PagedBatchPlan,
        export: list[Tensor] | None = None,
    ) -> Tensor:
        token_ids = torch.as_tensor(
            batch.token_ids, dtype=torch.int64, device=self.device
        )
        positions = torch.as_tensor(
            batch.positions, dtype=torch.int32, device=self.device
        )
        hidden = self._model.embed_tokens(token_ids)
        local = self._device_plan(batch.local)
        full = self._device_plan(batch.global_)
        local_wrapper, global_wrapper = self._plan_attention(batch, local, full)
        with (
            self._prefill_graphs()
            if batch.phase == BatchPhase.PREFILL
            else nullcontext()
        ):
            return self._run_transformer(
                hidden,
                positions,
                local,
                full,
                local_wrapper,
                global_wrapper,
                export=export,
            )

    # ----------------------------------------------------------- cuda graphs

    def _graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        """Synthetic decode rows that read only the reserved null slab."""

        batch_size, history_width = shape
        zeros = (0,) * batch_size
        inputs: dict[str, object] = {
            "token_ids": zeros,
            "positions": zeros,
            **capture_sampling_inputs(batch_size, self.config.vocab_size),
        }
        for name, width in (
            ("local", self.local_graph_page_capacity),
            ("global", history_width),
        ):
            inputs.update(
                {
                    f"{name}_kv_indptr": tuple(range(batch_size + 1)),
                    f"{name}_page_indices": (0,) * (batch_size * width),
                    f"{name}_last_page_lengths": (1,) * batch_size,
                    f"{name}_append_pages": zeros,
                    f"{name}_append_offsets": tuple(
                        row % PAGE_SIZE for row in range(batch_size)
                    ),
                }
            )
        return inputs

    def _plan_graph_attention(
        self, wrapper, indptr, indices, last, *, local: bool, non_blocking: bool = False
    ) -> None:
        config = self.config
        wrapper.plan(
            indptr,
            indices,
            last,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            PAGE_SIZE,
            pos_encoding_mode="NONE",
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.bfloat16,
            sm_scale=config.attention_scale,
            window_left=self.sliding_window - 1 if local else -1,
            disable_split_kv=True,
            non_blocking=non_blocking,
        )

    def _capture_page_attention(self, shape: GraphShape, *, local: bool):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        rows, history_width = shape
        width = self.local_graph_page_capacity if local else history_width
        workspace = self._graph_workspaces[0 if local else 1]

        def int_buffer(length: int, dtype=torch.int32) -> Tensor:
            return torch.empty(length, dtype=dtype, device=self.device)

        plan = DevicePagedPlan(
            qo_indptr=torch.arange(rows + 1, dtype=torch.int32, device=self.device),
            kv_indptr=int_buffer(rows + 1),
            page_indices=int_buffer(rows * width),
            last_page_lengths=int_buffer(rows),
            append_pages=int_buffer(rows, torch.int64),
            append_offsets=int_buffer(rows, torch.int64),
        )
        wrapper = BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=plan.kv_indptr,
            paged_kv_indices_buffer=plan.page_indices,
            paged_kv_last_page_len_buffer=plan.last_page_lengths,
            backend="fa2",
            use_tensor_cores=True,
        )
        self._plan_graph_attention(
            wrapper,
            torch.arange(rows + 1, dtype=torch.int32, device=self.device),
            torch.zeros(rows, dtype=torch.int32, device=self.device),
            torch.ones(rows, dtype=torch.int32, device=self.device),
            local=local,
        )
        return wrapper, plan

    def _new_decode_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        batch_size = shape[0]
        local_wrapper, local = self._capture_page_attention(shape, local=True)
        global_wrapper, full = self._capture_page_attention(shape, local=False)
        self._graph_attention[shape] = (local_wrapper, global_wrapper)

        token_ids = torch.empty(batch_size, dtype=torch.int64, device=self.device)
        positions = torch.empty(batch_size, dtype=torch.int32, device=self.device)
        output_ids = torch.empty(batch_size, dtype=torch.int64, device=self.device)
        sampling = self._sampler.empty(batch_size, self.device)
        timing = self._new_phase_timing("decode")

        def launch() -> None:
            if timing is not None:
                timing.mark(0)
            hidden = self._model.embed_tokens(token_ids)
            hidden = self._run_transformer(
                hidden, positions, local, full, local_wrapper, global_wrapper
            )
            logits = self._model.logits(hidden)
            self._graph_logits[shape] = logits
            self._sampler.sample_tensors(logits, sampling, out=output_ids)
            if timing is not None:
                timing.mark(1)

        inputs = {
            "token_ids": token_ids,
            "positions": positions,
            **local.graph_inputs("local"),
            **full.graph_inputs("global"),
        }
        inputs.update(self._sampler.graph_inputs(sampling))
        return CudaGraphStep(
            inputs=inputs, output=output_ids, launch=launch, phase_timing=timing
        )

    def _prepare_graph_attention(
        self, shape: GraphShape, inputs: dict[str, object]
    ) -> None:
        def tensor(values):
            return torch.as_tensor(values, dtype=torch.int32, device=self.device)

        for local, wrapper in zip(
            (True, False), self._graph_attention[shape], strict=True
        ):
            name = "local" if local else "global"
            indptr = inputs[f"{name}_kv_indptr"]
            pages = int(np.asarray(indptr)[-1])
            self._plan_graph_attention(
                wrapper,
                tensor(indptr),
                tensor(inputs[f"{name}_page_indices"])[:pages],
                tensor(inputs[f"{name}_last_page_lengths"]),
                local=local,
            )

    @staticmethod
    def _graph_page_inputs(
        name: str,
        plan: PagedAttentionPlan,
        *,
        active_rows: int,
        graph_rows: int,
        width: int,
    ) -> dict[str, object]:
        if len(plan.kv_indptr) != active_rows + 1 or (
            plan.kv_indptr[-1] > width and np.any(np.diff(plan.kv_indptr) > width)
        ):
            raise GraphInputError(f"{name} page table exceeds CUDA graph shape")
        count = int(plan.kv_indptr[-1])
        indices = np.zeros(graph_rows * width, dtype=np.int32)
        indices[:count] = plan.page_indices[:count]
        indptr = np.empty(graph_rows + 1, dtype=np.int32)
        indptr[: active_rows + 1] = plan.kv_indptr
        if graph_rows > active_rows:
            # Padded rows read one token of the reserved null slab.
            indptr[active_rows + 1 :] = np.arange(
                count + 1, count + 1 + graph_rows - active_rows
            )
        last = np.ones(graph_rows, dtype=np.int32)
        last[:active_rows] = plan.last_page_lengths
        append_pages = np.zeros(graph_rows, dtype=np.int64)
        append_offsets = np.arange(graph_rows, dtype=np.int64) % PAGE_SIZE
        append_pages[:active_rows] = plan.append_slots // PAGE_SIZE
        append_offsets[:active_rows] = plan.append_slots % PAGE_SIZE
        return {
            f"{name}_kv_indptr": indptr,
            f"{name}_page_indices": indices,
            f"{name}_last_page_lengths": last,
            f"{name}_append_pages": append_pages,
            f"{name}_append_offsets": append_offsets,
        }

    def _decode_graph_shape(self, rows: int, batch: PagedBatchPlan):
        history = int(np.diff(batch.global_.kv_indptr).max())
        local_width = int(np.diff(batch.local.kv_indptr).max())
        if local_width > self.local_graph_page_capacity:
            raise GraphInputError("sliding page table exceeds CUDA graph shape")
        return self._select_cuda_graph(
            "decode",
            match=lambda candidate: candidate[0] >= rows and candidate[1] >= history,
        )

    def _graph_forward(
        self, native: BatchPlan, batch: PagedBatchPlan
    ) -> ForwardOutput | None:
        if not self._cuda_graph_mode_enabled("decode"):
            return None
        active = native.num_sequences
        shape = self._decode_graph_shape(active, batch)
        if shape is None:
            return None
        graph_rows, history_width = shape
        token_ids = np.zeros(graph_rows, dtype=batch.token_ids.dtype)
        positions = np.zeros(graph_rows, dtype=np.int32)
        token_ids[:active] = batch.token_ids
        positions[:active] = batch.positions
        inputs: dict[str, object] = {"token_ids": token_ids, "positions": positions}
        for name, plan, width in (
            ("local", batch.local, self.local_graph_page_capacity),
            ("global", batch.global_, history_width),
        ):
            inputs.update(
                self._graph_page_inputs(
                    name,
                    plan,
                    active_rows=active,
                    graph_rows=graph_rows,
                    width=width,
                )
            )
        inputs.update(
            pad_sampling_inputs(
                self._sampler, native, self.config.vocab_size, graph_rows - active
            )
        )
        self._prepare_graph_attention(shape, inputs)
        output = self._run_cuda_graph("decode", shape, inputs)
        if native.needs_logprobs:
            return format_output(self._graph_logits[shape], output, native)
        return token_output(output[:active])

    # --------------------------------------------------------------- stepping

    def _build_batch_plan(
        self, plan: BatchPlan, *, lookahead: int = 0
    ) -> PagedBatchPlan:
        batch = build_paged_batch_plan(
            plan,
            self.cache_layout,
            prefill_chunk_size=self.prefill_chunk_size,
            decode_lookahead=lookahead,
        )
        if batch.phase == BatchPhase.DECODE:
            # Decode reads one window, so drop whole stale sliding pages before
            # they enter the attention plan or a graph page table. A verified
            # block's oldest query sits `lookahead` positions behind its
            # newest, so its window needs that many more keys retained.
            batch = replace(
                batch,
                local=trim_window(batch.local, self.sliding_window + lookahead),
            )
        return batch

    # ----------------------------------------------------------- speculation

    def _assign_context_slots(
        self, native: BatchPlan
    ) -> "npt.NDArray[np.int64] | None":
        """Give every sequence in the batch a drafter context row."""

        context = self._context
        if context is None:
            return None
        slots, fresh = context.table.assign(np.asarray(native.sequence_ids))
        # A recycled row must not expose a previous sequence's context.
        context.clear(fresh)
        return slots

    def _store_context(
        self,
        export: list[Tensor],
        take: "npt.NDArray[np.int64]",
        positions: "npt.NDArray[np.int64]",
        slots: "npt.NDArray[np.int64]",
    ) -> None:
        """Cache the drafter's view of committed target hidden states."""

        context = self._context
        if context is None or len(take) == 0:
            return
        if len(export) != len(self._export_layers):
            raise RuntimeError("the target forward did not export every layer")
        index = torch.as_tensor(take, dtype=torch.int64, device=self.device)
        hidden = torch.cat(
            [part.index_select(0, index) for part in export], dim=-1
        )
        device_positions = torch.as_tensor(
            positions, dtype=torch.int64, device=self.device
        )
        context.store(
            hidden,
            device_positions,
            torch.as_tensor(slots, dtype=torch.int64, device=self.device),
            self._cos[device_positions],
            self._sin[device_positions],
        )

    def _store_batch_context(
        self,
        export: list[Tensor],
        batch: PagedBatchPlan,
        slots: "npt.NDArray[np.int64]",
    ) -> None:
        """Cache a prompt chunk's trailing context, which the drafter can read.

        Only the newest `capacity` tokens of a chunk are kept: the ring could
        not hold more, and writing a position twice in one call would leave the
        winner unspecified.
        """

        context = self._context
        if context is None:
            return
        indptr = batch.token_indptr
        take: list[int] = []
        rows: list[int] = []
        for row in range(len(indptr) - 1):
            start, end = int(indptr[row]), int(indptr[row + 1])
            kept = min(end - start, context.capacity)
            take.extend(range(end - kept, end))
            rows.extend([int(slots[row])] * kept)
        selection = np.asarray(take, dtype=np.int64)
        self._store_context(
            export,
            selection,
            batch.positions[selection].astype(np.int64, copy=False),
            np.asarray(rows, dtype=np.int64),
        )

    def _speculative_forward(
        self, native: BatchPlan, batch: PagedBatchPlan
    ) -> "ForwardOutput | None":
        """Draft a block, verify it in one target pass and commit the prefix.

        Returns `None` whenever the batch cannot take the speculative path, so
        the caller falls back to ordinary target-only decode.
        """

        context, drafter = self._context, self._block_drafter
        if context is None or drafter is None:
            return None
        if native.needs_logprobs or native.needs_prompt_logprobs:
            # Scoring a verified block would need per-column logprobs the
            # target-only path already produces correctly.
            return None
        # Verification accepts a draft where it equals the target's maximum
        # logit token, which reproduces greedy decoding exactly and nothing
        # else. A sampled row has to go through the sampler, so the whole
        # batch falls back rather than silently serving greedy output.
        if any(params.temperature > 0.0 for params in native.sampling_params):
            return None
        lookahead = self.speculative_draft_tokens
        try:
            leased = self._build_batch_plan(native, lookahead=lookahead)
        except ValueError:
            # The Engine reserved a single step; decode one token instead.
            return None
        anchors = leased.positions
        if anchors.size == 0 or int(anchors.min()) <= 0:
            return None
        rows = len(leased.token_indptr) - 1
        slots = self._assign_context_slots(native)
        assert slots is not None
        width = lookahead + 1
        device_slots = torch.as_tensor(slots, dtype=torch.int64, device=self.device)
        device_anchors = torch.as_tensor(
            anchors, dtype=torch.int64, device=self.device
        )
        with use_default_dtype(torch.bfloat16), torch.device(self.device):
            drafts = (
                drafter.draft(
                    torch.as_tensor(
                        leased.token_ids, dtype=torch.int64, device=self.device
                    ),
                    device_anchors,
                    device_slots,
                    min(context.capacity, int(anchors.max())),
                )
                .cpu()
                .numpy()
            )
            try:
                expanded = expand_decode_batch(leased, drafts)
            except ValueError:
                return None
            export: list[Tensor] = []
            hidden = self._eager_transformer(native, expanded, export)
            targets = (
                self._model.logits(hidden).argmax(dim=-1).view(rows, width).cpu().numpy()
            )
        acceptance = self._speculation.accept(drafts.tolist(), targets.tolist())
        take: list[int] = []
        positions: list[int] = []
        owners: list[int] = []
        for row, processed in enumerate(acceptance.processed_counts):
            start = row * width
            anchor = int(anchors[row])
            take.extend(range(start, start + processed))
            positions.extend(range(anchor, anchor + processed))
            owners.extend([int(slots[row])] * processed)
        self._store_context(
            export,
            np.asarray(take, dtype=np.int64),
            np.asarray(positions, dtype=np.int64),
            np.asarray(owners, dtype=np.int64),
        )
        return token_output(acceptance.token_rows)

    @torch.inference_mode()
    @observe_execution
    def forward(self, plan: BatchPlan) -> ForwardOutput:
        self._check_cuda_graphs(plan.phase)
        batch = self._build_batch_plan(plan)
        with self._cuda_failure:
            if batch.phase == BatchPhase.DECODE:
                if self._block_drafter is not None:
                    verified = self._speculative_forward(plan, batch)
                    if verified is not None:
                        return verified
                graphed = self._graph_forward(plan, batch)
                if graphed is not None:
                    return graphed
            # Every committed token feeds the drafter's context, including the
            # prompt and any step that fell back to target-only decode.
            slots = self._assign_context_slots(plan)
            export: list[Tensor] | None = None if slots is None else []
            with use_default_dtype(torch.bfloat16), torch.device(self.device):
                hidden = self._eager_transformer(plan, batch, export)
                last = torch.as_tensor(
                    batch.last_token_indices, dtype=torch.int64, device=self.device
                )
                logits = self._model.logits(hidden[last])
                scores = prompt_scores(plan, hidden, self._model.logits)
                output = format_output(
                    logits,
                    self._sampler(logits, plan),
                    plan,
                    prompt_logprobs=scores,
                )
            if export is not None and slots is not None:
                self._store_batch_context(export, batch, slots)
            return output


__all__ = ["MuseGlimmerCudaRunner", "MuseKvArena", "plan_kv_capacity"]
