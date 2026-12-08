"""EP MoE layer bases for the standard routed + shared-expert forward and DeepSeek-V3 group-limited routing."""

from __future__ import annotations

from functools import partial
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.fp32_matmul import DISPATCH_GRAD_SUM, linear_fp32, replayed_linear_fp32_columns
from halo.kernels.moe_topk_select import supports_topk_select, topk_select
from halo.models.gradient_checkpointing import active_recompute_scope


class EPSharedExpertsMoELayerBase(EPMoELayerBase):
    """EP MoE layer whose ``forward`` routes the flattened tokens, then adds the shared expert, which reads the layer
    input. A subclass supplies ``route_tokens_to_experts`` over the fp32 router logits, or overrides
    :meth:`_route_hidden_states`, :meth:`_router_logits` (LFM-2) or :meth:`_shared_expert_output` (Qwen3.5)."""

    SUPPORTS_BIAS_BALANCING = True

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        """The routed plus shared output; with its block's ``residual`` (:meth:`supports_block_residual`) the block's
        output."""
        if residual is not None and not self.supports_block_residual():
            raise ValueError(
                f"{type(self).__name__} was handed its block's residual, but its block does not add its output to the "
                f"residual as the block's output (_OUTPUT_IS_RESIDUAL_TERM), so the residual sum cannot be its own."
            )
        orig_shape = hidden_states.shape
        flat = hidden_states.view(-1, orig_shape[-1])
        topk_indices, topk_weights, dispatched, shared_input = self._route_for_dispatch(flat, **kwargs)
        shared = getattr(self, self._shared_expert_attr, None) is not None
        shared_input = hidden_states if shared_input is None else shared_input.view(orig_shape)
        shared_fn = partial(self._shared_expert_output, shared_input) if shared else None
        return self._dispatch_compute_combine_shared(
            dispatched, topk_indices.long(), topk_weights.float(), hidden_states.dtype, orig_shape, shared_fn, residual
        )

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        return self.route_tokens_to_experts(self._router_logits(flat).float())

    def _route_for_dispatch(
        self, flat: torch.Tensor, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """:meth:`_route_hidden_states`, the tensor the dispatch reads (``flat``, or a view of it whose gradient the
        router's backward takes to add its own to) and the one the shared expert reads, None for the layer input."""
        return (*self._route_hidden_states(flat, **kwargs), flat, None)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Of a ``(logits, weights, indices)`` router output only the family-native logits are kept, since routing
        replay and balancing re-derive the rest."""
        # Disable autocast so the gate matmul runs at the input dtype (upcast when fp32_router).
        with torch.amp.autocast("cuda", enabled=False):
            router_output = self.gate(self._router_input(flat))
        return router_output[0] if isinstance(router_output, tuple) else router_output

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return getattr(self, self._shared_expert_attr)(hidden_states)

    def _route_router_choice_or_biased(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``(logits, weights, indices)`` router's own choice, or with a balancing bias :meth:`_biased_route`."""
        with torch.amp.autocast("cuda", enabled=False):
            router_output = self.gate(self._router_input(flat))
        if not (isinstance(router_output, tuple) and len(router_output) == 3):
            raise RuntimeError(
                f"{type(self.gate).__name__} returned {type(router_output)} (expected a 3-tuple of "
                f"logits/scores/indices) — transformers changed the router contract; update {type(self).__name__}."
            )
        router_logits, topk_weights, topk_indices = router_output
        if self._transient_balancing_bias(router_logits) is None:
            return self._replay_router_choice(router_logits, topk_indices, topk_weights)
        return self._biased_route(router_logits)


class EPGroupLimitedMoELayerBase(EPSharedExpertsMoELayerBase):
    """EP MoE layer routing DeepSeek-V3 style: score -> selection-only bias -> group-limited top-k. The sharing
    families differ only in the score function, optional routing knobs and renormalization floor, so a mis-ordered
    bias add cannot land in one alone. ``n_group: 1`` is plain top-k."""

    # Routing knobs this family genuinely does not declare (Laguna and Step-3.7 carry no group limiting or
    # ``norm_topk_prob``). Any other absence is an upstream rename, where the neutral default would be a wrong live
    # value (routed scaling 1.0 instead of the block's 2.5), so resolution raises.
    _OPTIONAL_ROUTING_KNOBS: tuple[str, ...] = ()

    # Whether the logits are ``linear_fp32`` of the tokens and the gate's weight, computed here rather than by the
    # family's router module. The gate weights then read only the selected logits, through elementwise scores, so a
    # reentrant recompute replays the first pass's selection and computes no logits.
    _LINEAR_FP32_ROUTER: ClassVar[bool] = False

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """Resolve the knobs :meth:`_group_limited_topk` reads off the block, its router, then its config; a knob
        none declares raises unless listed in :attr:`_OPTIONAL_ROUTING_KNOBS`."""
        super()._adopt_routing(original_layer)
        sources = (original_layer, self.gate, getattr(original_layer, "config", None))

        def _resolve(names: str | tuple[str, ...], default):
            spellings = (names,) if isinstance(names, str) else names
            for name in spellings:
                for source in sources:
                    if source is not None and hasattr(source, name):
                        return getattr(source, name)
            # Any spelling opts the knob out: a family whose router only carries the alias must be
            # able to declare it, and the two names are one knob.
            if not set(spellings) & set(self._OPTIONAL_ROUTING_KNOBS):
                raise AttributeError(
                    f"{type(self).__name__} resolved none of {spellings} off "
                    f"{type(original_layer).__name__}, its router or its config — the family renamed "
                    f"the knob upstream. Defaulting to {default!r} would silently change every routed "
                    f"weight this layer emits. Declare it in _OPTIONAL_ROUTING_KNOBS if this family "
                    f"genuinely has no such knob."
                )
            return default

        # The ``*TopkRouter`` modules spell it ``num_group``, configs ``n_group``; missing it disables
        # group-limited routing.
        self.n_group = _resolve(("n_group", "num_group"), 1)
        self.topk_group = _resolve("topk_group", 1)
        self.norm_topk_prob = _resolve("norm_topk_prob", True)
        self.routed_scaling_factor = float(_resolve("routed_scaling_factor", 1.0))

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        return (
            *super()._init_summary_extras(original_layer),
            f"n_group={self.n_group}",
            f"topk_group={self.topk_group}",
            f"norm_topk_prob={self.norm_topk_prob}",
            f"routed_scaling_factor={self.routed_scaling_factor}",
        )

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        if not self._LINEAR_FP32_ROUTER:
            return super()._router_logits(flat)
        with torch.amp.autocast("cuda", enabled=False):
            return linear_fp32(flat, self.gate.weight)

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._LINEAR_FP32_ROUTER:
            return super()._route_hidden_states(flat, **kwargs)
        return self._route_for_dispatch(flat, **kwargs)[:2]

    def _route_for_dispatch(
        self, flat: torch.Tensor, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """A ``_LINEAR_FP32_ROUTER`` family gates on the selected logits as replayed columns of the router's product
        (:func:`replayed_linear_fp32_columns`), whose backward reads their gradient alone, in every pass that takes a
        gradient, checkpointed or not; the logits and the selection take none. In a reentrant checkpoint the first pass
        keeps the selection and its logits, and the recompute gates on them without computing logits. Where ``flat``
        takes a gradient the dispatch and the shared expert read views of it the replay returns, whose gradients its
        backward sums with its own (:data:`DISPATCH_GRAD_SUM`)."""
        if not self._LINEAR_FP32_ROUTER:
            return super()._route_for_dispatch(flat, **kwargs)
        scope = active_recompute_scope()
        slot = scope.slot(self, "router") if scope is not None and scope.is_reentrant else None
        if slot is not None and scope.is_recompute:
            indices, selected = slot.pop("indices"), slot.pop("logits")
        elif torch.is_grad_enabled():
            with torch.no_grad():
                logits = self._router_logits(flat).float()
                scores = self._routing_scores(logits)
                indices = self._fused_expert_choice(scores)
                if indices is None:
                    indices = self._group_limited_topk(self._selection_scores(scores), scores)[0]
                selected = logits.gather(1, indices)
        else:
            logits = self._router_logits(flat).float()
            indices, weights = self.route_tokens_to_experts(logits)
            if slot is not None:
                slot.update(indices=indices, logits=logits.gather(1, indices))
            return indices, weights, flat, None
        shared_input = None
        if DISPATCH_GRAD_SUM and flat.requires_grad:
            readers = 2 if getattr(self, self._shared_expert_attr, None) is not None else 1
            dispatched, *shared, logits = replayed_linear_fp32_columns(
                flat, self.gate.weight, indices, selected, readers
            )
            shared_input = shared[0] if shared else None
        else:
            dispatched, logits = flat, replayed_linear_fp32_columns(flat, self.gate.weight, indices, selected)
        return indices, self._selected_gate_weights(self._routing_scores(logits)), dispatched, shared_input

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """Scores selection and gate weights both read: sigmoid, the DeepSeek-V3 form (Mistral4 uses softmax)."""
        return router_logits.sigmoid()

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Select on the biased scores; weights read the unbiased ones. Plain top-k selects in one kernel
        (:func:`topk_select`), the same indices in the same order as the torch selection."""
        scores = self._routing_scores(router_logits)
        indices = self._fused_expert_choice(scores)
        if indices is None:
            return self._group_limited_topk(self._selection_scores(scores), scores)
        return indices, self._selected_gate_weights(scores.gather(1, indices))

    def _fused_expert_choice(self, scores: torch.Tensor) -> torch.Tensor | None:
        """Plain top-k's indices over the biased ``scores`` in one kernel, the routing replay applied; None where group
        limiting or the kernel's bounds leave the selection to :meth:`_group_limited_topk`."""
        if self.n_group != 1 or not supports_topk_select(scores, self.top_k):
            return None
        return self._apply_routing_replay(topk_select(scores.detach(), self.top_k, self._selection_biases(scores)))

    def _group_limited_topk(
        self, scores_for_select: torch.Tensor, gate_scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.n_group > 1:
            experts_per_group = self.num_experts // self.n_group
            group_scores = scores_for_select.view(-1, self.n_group, experts_per_group).topk(2, dim=-1)[0].sum(dim=-1)
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1).expand(-1, self.n_group, experts_per_group).reshape(-1, self.num_experts)
            )
            # -inf, not 0.0: scores are sigmoid(logits)+bias (positive), so a 0.0 fill leaves a group beatable.
            scores_for_select = scores_for_select.masked_fill(~score_mask.bool(), float("-inf"))

        topk_indices = torch.topk(scores_for_select, k=self.top_k, dim=-1, sorted=False)[1]
        topk_indices = self._apply_routing_replay(topk_indices)
        return topk_indices, self._selected_gate_weights(gate_scores.gather(1, topk_indices))

    def _selected_gate_weights(self, selected_scores: torch.Tensor) -> torch.Tensor:
        if self.norm_topk_prob:
            selected_scores = self._renormalize_topk_weights(selected_scores)
        return selected_scores * self.routed_scaling_factor
