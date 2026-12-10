"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag, env_non_negative_int
from halo.fallbacks import record_fallback
from halo.kernels.fused_glu import is_relu_squared_activation
from halo.kernels.gpu_fallback import warm_or_fall_back
from halo.kernels.moe_gate_scale import gate_scaled, relu_squared, warm_relu_squared
from halo.models.moe.family_specs import NEMOTRON_H
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# On Hopper, where the routed experts run torch's grouped GEMMs, their plain relu2 (two kernels forward, three backward
# over the [rows, width] plane) runs as relu_squared's one kernel each way with the same bits, from this many elements.
ROUTED_RELU2_KERNEL = env_flag("HALO_HOPPER_PLAIN_RELU2", False)
ROUTED_RELU2_MIN_ELEMENTS = env_non_negative_int("HALO_HOPPER_PLAIN_RELU2_MIN_ELEMENTS", 4096 * 6 * 1856)


@functools.cache
def _log_routed_relu2(message: str) -> None:
    """``message`` at INFO, once per process."""
    logger.info(message)


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    # ``NemotronHBlock`` adds the MoE's output to its residual and returns the sum.
    _OUTPUT_IS_RESIDUAL_TERM = True

    # The MoE is its block's whole mixer, so the last block's output reaches only the final norm and the head.
    _FINAL_BLOCK_ROW_LOCAL = True

    # The Nemotron-H patches register ``NemotronHBlock`` graph-safe.
    _CHECKPOINT_GRAPHS = True

    # The reentrant recompute skips the unused expert output: Lightning's loss checks hold on 8 GPUs with the routing
    # weight rounded into the activation.
    _RECOMPUTE_SKIPS_UNUSED_OUTPUT = True

    # ``NemotronHTopkRouter`` computes its logits in fp32 from the bf16 weight; ``linear_fp32`` keeps that on the
    # tensor cores.
    _LINEAR_FP32_ROUTER = True

    # Latched off the adopted activation: relu2 fuses into the routing-weight kernel.
    _relu_squared: bool = False
    # Latched by the kernel warm-up under HALO_HOPPER_PLAIN_RELU2: the plain routed relu2 may take relu_squared.
    _routed_relu2_kernel: bool = False

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        self._relu_squared = is_relu_squared_activation(self.act_fn)
        self._expert_ffn_activation = "relu_sq" if self._relu_squared else None
        if not self._relu_squared:
            record_fallback(
                "nemotron-h-experts-not-relu2",
                "%s's expert activation %r is not ReLU² bit for bit: its experts take torch's grouped path, without "
                "the "
                "quack expert FFN or the fused gate kernel, and the sync-free budget's floor",
                type(self).__name__,
                self.act_fn,
                expected=False,
            )

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        if not self._expert_kernels_warmed and self._supports_routed_relu2_kernel(device, dtype):
            # As the expert warm-up runs: grad on, inference mode off, and identity saved-tensor hooks against a
            # surrounding non-reentrant checkpoint's.
            hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
            with torch.inference_mode(False), torch.enable_grad(), hooks:
                self._routed_relu2_kernel = warm_or_fall_back(
                    lambda: warm_relu_squared(self._expert_intermediate_width(), device, dtype),
                    lambda: None,
                    "the routed relu2 kernel",
                )
            if self._routed_relu2_kernel and is_global_main_process():
                _log_routed_relu2(
                    f"{type(self).__name__}: the routed relu2 runs as one kernel each way from "
                    f"{ROUTED_RELU2_MIN_ELEMENTS} elements (HALO_HOPPER_PLAIN_RELU2)"
                )
        super()._warm_expert_kernels(device, dtype, hidden, top_k)

    def _supports_routed_relu2_kernel(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Whether HALO_HOPPER_PLAIN_RELU2 applies: a bf16 relu2 layer on a Hopper (SM90) GPU, the one whose routed
        experts stay on torch's grouped GEMMs; elsewhere the activation staying eager is an expected fallback."""
        if not (ROUTED_RELU2_KERNEL and self._relu_squared and device.type == "cuda"):
            return False
        major, minor = torch.cuda.get_device_capability(device)
        if major == 9 and dtype == torch.bfloat16:
            return True
        record_fallback(
            "hopper-relu2-off:gpu",
            "HALO_HOPPER_PLAIN_RELU2 is on, but the routed relu2 stays eager on SM%d%d at %s: the kernel path is offered "
            "on Hopper (SM90) at bf16 only.",
            major,
            minor,
            dtype,
            expected=True,
        )
        return False

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        with torch.amp.autocast("cuda", enabled=False):
            if self._takes_routed_relu2_kernel(tokens):
                return relu_squared(tokens)
            return self.act_fn(tokens)

    def _takes_routed_relu2_kernel(self, tokens: torch.Tensor) -> bool:
        """Whether a call's relu2 takes the latched kernel: a bf16 ``[rows, width]`` CUDA plane of at least
        HALO_HOPPER_PLAIN_RELU2_MIN_ELEMENTS, outside torch.compile, which traces the eager form."""
        if not (self._routed_relu2_kernel and tokens.is_cuda and tokens.ndim == 2 and tokens.dtype == torch.bfloat16):
            return False
        if torch.compiler.is_compiling():
            _log_routed_relu2("HALO_HOPPER_PLAIN_RELU2: the routed relu2 stays eager under torch.compile.")
            return False
        return tokens.numel() >= ROUTED_RELU2_MIN_ELEMENTS

    def _gate_scaled_activation(
        self, tokens: torch.Tensor, gate_weights: torch.Tensor, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The activation with each row scaled by its routing weight, in one kernel where the activation is relu2."""
        if self._relu_squared:
            return gate_scaled(tokens, gate_weights, relu_squared=True, rows=rows)
        return gate_scaled(self._expert_activation(tokens), gate_weights, rows=rows)

    def _glu_ffn(
        self,
        x: torch.Tensor,
        proj: Callable[[torch.Tensor, str], torch.Tensor],
        gate_weights: torch.Tensor | None = None,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = proj(x, "up_proj")
        if gate_weights is None and rows is not None and self._relu_squared and not torch.is_grad_enabled():
            # A no-grad first pass over a padded sort: relu2 by the kernel that skips the padding, the same bits.
            return proj(
                gate_scaled(hidden, hidden.new_ones(hidden.shape[0]), relu_squared=True, rows=rows), "down_proj"
            )
        if gate_weights is None:
            return proj(self._expert_activation(hidden), "down_proj")
        return proj(self._gate_scaled_activation(hidden, gate_weights, rows), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _dispatch_compute_combine(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        under: Callable[[], torch.Tensor] | None = None,
    ):
        latent = self.fc1_latent_proj(flat)
        if under is None:
            return self.fc2_latent_proj(super()._dispatch_compute_combine(latent, experts, weights, input_dtype))
        routed, shared = super()._dispatch_compute_combine(latent, experts, weights, input_dtype, under=under)
        return self.fc2_latent_proj(routed), shared

    def _combined_value_read_in_recompute(self) -> bool:
        # A latent's fc2 weight gradient reads the combined rows; without a latent (Lightning) it is an Identity.
        return not isinstance(self.fc2_latent_proj, nn.Identity)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
