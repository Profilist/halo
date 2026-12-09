#!/usr/bin/env python
"""Loud fallbacks: each path that takes a slower or different route logs one ``[halo-fallback]`` line per process per
kind, expected gates at INFO and the rest at WARNING as UNEXPECTED, strict mode raises on an unexpected one, and the
train end's one gather lists every kind any rank took."""

import functools
import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import TrainerState

from halo import fallbacks
from halo.callbacks import recompute_plan as plan_callback
from halo.distributed.expert_parallel.deepep import backends as ep_backends
from halo.distributed.expert_parallel.deepep.dispatcher import AgreedDispatch
from halo.distributed.expert_parallel.families import nemotron_h as ep_nemotron_h
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.nvlink import requested_nvlink_domain_size
from halo.entrypoints.script import run_trainer
from halo.fallbacks import PREFIX, FallbackError, FallbackTally, log_fallback_summary, record_fallback
from halo.kernels import gpu_fallback, moe_expert_ffn
from halo.kernels.fused_glu import is_relu_squared_activation
from halo.kernels.lowp import mxfp8_linear, quantization
from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend
from halo.models import checkpoint_graphs, kernel_warmups
from halo.models.attention import selection
from halo.models.families import nemotron_h
from halo.optimizers import adamw_bf16
from halo.optimizers.muon import build_muon_optimizer
from tests.common.gloo import run_gloo_ranks

_RANK_ZERO_RUNTIME = SimpleNamespace(
    parallelism_config=SimpleNamespace(
        has_ep_group=False,
        is_cp_mode=False,
        is_tp_mode=False,
        is_expert_tp_mode=False,
        is_pp_mode=False,
        data_parallel_size=1,
    ),
    mode_suffix="ddp",
    resume_checkpoint=None,
)


@pytest.fixture(autouse=True)
def fresh_tallies(monkeypatch):
    """Each test starts with no fallback taken in the process, so its first of a kind logs."""
    monkeypatch.setattr(fallbacks, "_tallies", {})
    monkeypatch.setattr(fallbacks, "STRICT", False)


def _fallback_lines(caplog) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == fallbacks.__name__]


def test_an_expected_gate_logs_once_at_info_and_counts_every_call(caplog):
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        for rows in (100, 200, 300):
            record_fallback("mxfp8-test:rows", "%d rows, below %d", rows, 4096, expected=True)
    (line,) = _fallback_lines(caplog)
    assert line.levelno == logging.INFO
    assert line.getMessage() == f"{PREFIX} expected mxfp8-test:rows on rank 0: 100 rows, below 4096"
    assert fallbacks.taken_fallbacks() == {"mxfp8-test:rows": FallbackTally(True, 3, "100 rows, below 4096")}


def test_an_unexpected_fallback_warns_once_and_each_kind_on_its_own(caplog):
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        for _ in range(2):
            record_fallback("kernel-off:a", "Warming a raised", expected=False)
            record_fallback("kernel-off:b", "Warming b raised", expected=False)
    lines = _fallback_lines(caplog)
    assert [line.levelno for line in lines] == [logging.WARNING, logging.WARNING]
    assert [line.getMessage() for line in lines] == [
        f"{PREFIX} UNEXPECTED kernel-off:a on rank 0: Warming a raised",
        f"{PREFIX} UNEXPECTED kernel-off:b on rank 0: Warming b raised",
    ]
    assert {kind: tally.count for kind, tally in fallbacks.taken_fallbacks().items()} == {
        "kernel-off:a": 2,
        "kernel-off:b": 2,
    }


def test_strict_mode_raises_on_every_unexpected_fallback_and_never_on_an_expected_gate(monkeypatch):
    monkeypatch.setattr(fallbacks, "STRICT", True)
    record_fallback("mxfp8-test:rows", "below the threshold", expected=True)
    for _ in range(2):
        with pytest.raises(FallbackError, match=r"UNEXPECTED graph-eager:Block:capture-raised on rank 0: boom"):
            record_fallback("graph-eager:Block:capture-raised", "boom", expected=False)
    assert fallbacks.taken_fallbacks()["graph-eager:Block:capture-raised"].count == 2


def test_the_summary_merges_every_rank_unexpected_kinds_first(caplog):
    per_rank = [
        {"mxfp8-test:rows": FallbackTally(True, 5, "rank 0's rows")},
        {
            "mxfp8-test:rows": FallbackTally(True, 7, "rank 1's rows"),
            "kernel-off:quack": FallbackTally(False, 1, "Warming the quack expert FFN raised"),
        },
    ]
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        log_fallback_summary(per_rank)
    lines = _fallback_lines(caplog)
    assert [line.getMessage() for line in lines] == [
        f"{PREFIX} summary: 2 kinds, 1 unexpected, on 2 ranks",
        f"{PREFIX} summary UNEXPECTED kernel-off:quack: 1 times on 1/2 ranks; Warming the quack expert FFN raised",
        f"{PREFIX} summary expected mxfp8-test:rows: 12 times on 2/2 ranks; rank 0's rows",
    ]
    assert {line.levelno for line in lines} == {logging.WARNING}


def test_the_summary_of_a_clean_run_says_none(caplog):
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        log_fallback_summary([{}, {}])
    assert [line.getMessage() for line in _fallback_lines(caplog)] == [f"{PREFIX} summary: none on 2 ranks"]


class _Trainer:
    """A trainer whose training takes a fallback of its rank's own, and a gate every rank takes."""

    def __init__(self, rank: int):
        self.callback_handler = SimpleNamespace(callbacks=[])
        self.state = TrainerState(max_steps=1, global_step=1)
        self.model = nn.Module()
        self.rank = rank

    def train(self, resume_from_checkpoint=None):
        record_fallback("mxfp8-test:rows", "rank %d's rows", self.rank, expected=True)
        if self.rank == 1:
            record_fallback("kernel-off:rank-one", "only rank 1's warm-up raised", expected=False)

    def cleanup_ep(self):
        pass


def _summary_worker(rank: int, out: str) -> None:
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    fallbacks.logger.addHandler(handler)
    run_trainer(_Trainer(rank), _RANK_ZERO_RUNTIME, method_name="SFT")
    if rank == 0:
        with open(out, "w") as handle:
            handle.write("\n".join(line for line in records if " summary" in line))


def test_the_train_end_summary_gathers_every_rank(tmp_path):
    """One gather after training: rank 0's summary holds the kind only rank 1 took, and both ranks' counts."""
    out = tmp_path / "summary.txt"
    run_gloo_ranks(_summary_worker, 2, str(out))
    assert out.read_text().splitlines() == [
        f"{PREFIX} summary: 2 kinds, 1 unexpected, on 2 ranks",
        f"{PREFIX} summary UNEXPECTED kernel-off:rank-one: 1 times on 1/2 ranks; only rank 1's warm-up raised",
        f"{PREFIX} summary expected mxfp8-test:rows: 2 times on 2/2 ranks; rank 0's rows",
    ]


# --- Each instrumented path: one trigger that takes it once, run twice by the test. ---------------------------------


def _hopper(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (9, 0))


def _raise(error: BaseException):
    raise error


def _kernel_warm_up_raises(monkeypatch):
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", True)
    gpu_fallback.warm_or_fall_back(lambda: _raise(RuntimeError("ptxas fatal")), lambda: None, "the Gluon kernels")


def _gluon_off_hopper(monkeypatch):
    _hopper(monkeypatch)
    gpu_fallback._is_sm100_family.__wrapped__(torch.device("cuda", 0))


class _FailsFirst:
    def __init__(self):
        self.calls, self.__name__ = 0, "warm_failing_once"

    def __call__(self, _model):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("cold cache")


def _split_warm_up_raises(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    monkeypatch.setattr(kernel_warmups, "_parts", {})
    kernel_warmups.register_kernel_warmup(_FailsFirst())
    kernel_warmups.warm_registered_kernels(nn.Linear(1, 1), share=(0, 1, lambda: None))


def _quack_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "quack", None)
    assert moe_expert_ffn._quack.__wrapped__() is None


def _mxfp8_off_hopper(monkeypatch):
    _hopper(monkeypatch)
    assert not mxfp8_linear.supports_mxfp8_gemms.__wrapped__(torch.device("cuda", 0))


def _quack_off_hopper(monkeypatch):
    _hopper(monkeypatch)
    assert moe_expert_ffn._configs.__wrapped__(torch.device("cuda", 0)) is None


def _activation_probe_raises(monkeypatch):
    assert not is_relu_squared_activation(lambda x: _raise(RuntimeError("bad activation")))


def _nemotron_h_experts_not_relu2(monkeypatch):
    monkeypatch.setattr(EPGroupLimitedMoELayerBase, "_adopt_expert_compute", lambda self, original, experts: None)
    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(layer)
    layer.act_fn = torch.nn.functional.silu
    original = SimpleNamespace(fc1_latent_proj=None, fc2_latent_proj=None)
    EPNemotronHMoELayer._adopt_expert_compute(layer, original, None)
    assert layer._expert_ffn_activation is None


def _lowp_compile_raises(monkeypatch):
    monkeypatch.setattr(quantization, "_compiled_round_trip", None)
    monkeypatch.setattr(quantization, "_compile_failed", False)
    monkeypatch.setattr(quantization.torch, "compile", lambda *args, **kwargs: _raise(RuntimeError("no inductor")))
    quantization._round_trip(torch.ones(2, 32), "mxfp8", -1)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, hidden):
        return self.proj(hidden)


def _graphs() -> checkpoint_graphs._LayerGraphs:
    block = _Block()
    graphs = checkpoint_graphs._LayerGraphs(block)
    graphs._block = block  # held, as the graphs keep a weak reference
    return graphs


def _capture_warm_up_raises(monkeypatch):
    def refused(*args, **kwargs):
        raise checkpoint_graphs._Refused("its warm-up raised CUDA error: out of memory", "warmup-raised")

    monkeypatch.setattr(checkpoint_graphs, "_CapturedLayer", refused)
    graphs, call = _graphs(), SimpleNamespace(key=1)
    assert [graphs.run(call, lambda: "eager") for _ in range(checkpoint_graphs.CAPTURE_CALL)] == ["eager"] * 2
    assert graphs.refused


def _first_two_calls_differ(monkeypatch):
    graphs = _graphs()
    assert graphs.run(SimpleNamespace(key=1), lambda: "eager") == "eager"
    assert graphs.run(SimpleNamespace(key=2), lambda: "eager") == "eager"


def _recompute_free_capture_dropped(monkeypatch):
    graphs = _graphs()
    graphs.captured = SimpleNamespace(recomputes=False)
    graphs.drop_recompute_free_capture(torch.zeros(checkpoint_graphs.graph_tokens() + 1, 4))
    assert graphs.captured is None and graphs.refused


def _backward_capture_failed(monkeypatch):
    graphs = _graphs()
    graphs.captured = SimpleNamespace(dropped=True)
    assert graphs._live_capture(graphs._block) is None and graphs.refused


def _checkpoint_takes_more_than_the_hidden_state(monkeypatch):
    graphs = _graphs()
    hidden = torch.zeros(2, 4)
    forward = functools.partial(_Block.forward, graphs._block)
    assert graphs.call(forward, (hidden, hidden), {}, checkpoint_graphs.graph_tokens()) is None


def _zero_copy_buffer_busy(monkeypatch):
    graphs = _graphs()
    graphs.captured = SimpleNamespace(
        key=1,
        pending=False,
        dropped=False,
        reads_parameters_of=lambda call: True,
        shares_live_buffer=lambda call: True,
    )
    assert graphs.run(SimpleNamespace(key=1), lambda: "eager") == "eager"


def _unchecked_first_call_capture_refused(monkeypatch):
    def refused(*args, **kwargs):
        raise checkpoint_graphs._Refused("its warm-up raised CUDA error: out of memory", "warmup-raised")

    monkeypatch.setattr(checkpoint_graphs, "_CapturedLayer", refused)
    graphs = _graphs()
    assert graphs.run(SimpleNamespace(key=1), lambda: "eager", capture_at=1) == "eager"
    assert graphs.refused


def _cpu_agree(monkeypatch, *, gloo: bool, world: int, group_size: int, build=None):
    monkeypatch.setattr(ep_backends, "EP_CPU_AGREE", True)
    monkeypatch.setattr(ep_backends, "has_process_group", lambda: True)
    monkeypatch.setattr(ep_backends, "_cpu_world_gloo", [])
    monkeypatch.setattr(ep_backends.dist, "is_gloo_available", lambda: gloo)
    monkeypatch.setattr(ep_backends.dist, "get_world_size", lambda group=None: world if group is None else group_size)
    if build is not None:
        monkeypatch.setattr(ep_backends.dist, "new_group", build)
    return ep_backends._gloo_agree_group(object())


def _cpu_agree_without_gloo(monkeypatch):
    assert _cpu_agree(monkeypatch, gloo=False, world=8, group_size=8) is None


def _cpu_agree_on_a_subgroup(monkeypatch):
    assert _cpu_agree(monkeypatch, gloo=True, world=8, group_size=4) is None


def _cpu_agree_build_fails(monkeypatch):
    with pytest.raises(RuntimeError, match="gloo transport"):
        _cpu_agree(
            monkeypatch,
            gloo=True,
            world=8,
            group_size=8,
            build=lambda **kwargs: _raise(RuntimeError("gloo transport")),
        )


def _hopper_relu2_off_blackwell(monkeypatch):
    monkeypatch.setattr(ep_nemotron_h, "ROUTED_RELU2_KERNEL", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 3))
    layer = SimpleNamespace(_relu_squared=True)
    assert not EPNemotronHMoELayer._supports_routed_relu2_kernel(layer, torch.device("cuda", 0), torch.bfloat16)


def _graph_call(monkeypatch, agreed: AgreedDispatch, digest):
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", 2048)
    layer = SimpleNamespace(
        expert_load_counter=None,
        top_k=2,
        dispatcher=SimpleNamespace(agree_dispatch=lambda *args, **kwargs: agreed),
        _placement_counts=None,
        _expert_table=None,
    )
    _, replayable = ep_layer.EPMoELayerBase._agree_graph_call(layer, 1024, digest)
    assert not replayable


_AGREED = AgreedDispatch(buffer=object(), capacity=1024, tokens_uniform=True, call_digest=7)


def _moe_block_refused(monkeypatch):
    _graph_call(monkeypatch, _AGREED, None)


def _moe_ranks_disagree(monkeypatch):
    _graph_call(monkeypatch, _AGREED._replace(call_digest=None), lambda: 7)


def _moe_past_the_budget(monkeypatch):
    _graph_call(monkeypatch, _AGREED._replace(capacity=4096), lambda: 7)


def _moe_tokens_differ(monkeypatch):
    _graph_call(monkeypatch, _AGREED._replace(tokens_uniform=False), lambda: 7)


def _sync_free_off_hopper(monkeypatch):
    _hopper(monkeypatch)
    assert not ep_layer._supports_worst_case_receive.__wrapped__()


def _budget_layer(activation: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        _resident_device=lambda: torch.device("cuda", 0),
        _expert_ffn_activation=activation,
        down_proj=SimpleNamespace(dtype=torch.bfloat16),
        ep_size=8,
        top_k=6,
        dispatcher=SimpleNamespace(wire_width=2688),
        _expert_intermediate_width=lambda: 1856,
    )


def _budget_without_quack(monkeypatch):
    floor = ep_layer.EP_SYNC_FREE_BUDGETS[-1]
    assert ep_layer.EPMoELayerBase._resolve_sync_free_budget(_budget_layer(None)) == floor


def _budget_on_a_small_device(monkeypatch):
    monkeypatch.setattr(ep_layer, "EXPERT_FFN_ENABLED", True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=80 << 30))
    budget = ep_layer.EPMoELayerBase._resolve_sync_free_budget(_budget_layer("relu_sq"))
    assert budget == ep_layer.EP_SYNC_FREE_BUDGETS[-1]


def _budget_past_the_memory_share(monkeypatch):
    monkeypatch.setattr(ep_layer, "EXPERT_FFN_ENABLED", True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=288 << 30))
    largest = ep_layer.EP_SYNC_FREE_BUDGETS[0]
    monkeypatch.setattr(
        ep_layer, "sync_free_worst_case_bytes", lambda tokens, **kw: 1 << 50 if tokens == largest else 0
    )
    budget = ep_layer.EPMoELayerBase._resolve_sync_free_budget(_budget_layer("relu_sq"))
    assert budget == ep_layer.EP_SYNC_FREE_BUDGETS[1]


def _dispatch_past_the_budget(monkeypatch):
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_DISPATCH", True)
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", 2048)
    layer = SimpleNamespace(
        _dispatch_stays_on_device=lambda: True,
        _in_graph_forward=True,
        dispatcher=SimpleNamespace(agree_dispatch=lambda tokens, top_k: SimpleNamespace(capacity=8192)),
    )
    assert not ep_layer.EPMoELayerBase._agree_sync_free(layer, 8192, 6)


def _expert_rows_below_the_mxfp8_threshold(monkeypatch):
    layer = SimpleNamespace(_quack_expert_mxfp8=True, experts_per_rank=16, _expert_slots=lambda *args: 100)
    assert not EPExpertComputeMixin._runs_mxfp8(layer, None, None, None)


def _deepep_destroy_raises(monkeypatch):
    ep_backends._destroy([SimpleNamespace(destroy=lambda: _raise(RuntimeError("barrier timed out")))])


def _deepep_sm_count_divides_by_zero(monkeypatch):
    monkeypatch.setattr(ep_backends, "DEEPEP_NUM_SMS", 0)
    backend = SimpleNamespace(
        buffer=SimpleNamespace(get_theoretical_num_sms=lambda *args: _raise(ZeroDivisionError())),
        _d=SimpleNamespace(num_experts=128, dispatch_group=None),
    )
    sms = ep_backends._ElasticBackend._agree_num_sms(backend, 6)
    assert sms == ep_backends.DEEPEP_DEFAULT_INTERNODE_NUM_SMS


def _no_moe_layer_to_patch(monkeypatch):
    apply_ep_layers(nn.Sequential(nn.Linear(2, 2)), SimpleNamespace(ep_size=1, expert_tp_size=1, ep_group_size=1))


def _non_positive_nvlink_domain(monkeypatch):
    monkeypatch.setenv("NVLINK_DOMAIN_SIZE", "0")
    assert requested_nvlink_domain_size() is None


def _edge_mamba_layer(monkeypatch):
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_PROJECTIONS", object())
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_EDGE_LAYERS", 1)
    mixer = SimpleNamespace(config=SimpleNamespace(layers_block_type=["mamba"] * 4), layer_idx=0)
    assert nemotron_h._projection_kernels(mixer, torch.zeros(1, 8, 4)) is None


def _projections_below_the_token_threshold(monkeypatch):
    assert nemotron_h._mxfp8_kernels(object(), torch.zeros(1, 8, 4), 32, nn.Linear(4, 4)) is None


def _projections_the_gemm_does_not_take(monkeypatch):
    assert nemotron_h._mxfp8_kernels(object(), torch.zeros(1, 64, 4), 32, nn.Linear(4, 4)) is None


def _mamba_scan_off_triton(monkeypatch):
    monkeypatch.setattr(nemotron_h, "_grouped_chunk_scan", lambda *args: "torch body")
    hidden = torch.zeros(1, 8, 2, 4)
    assert nemotron_h._chunk_scan(
        hidden, None, None, torch.zeros(1, 8, 1, 4), None, 4, None, None, None, True, ()
    ) == ("torch body")


def _detect_attention(monkeypatch, capability, probe=None):
    monkeypatch.setattr(selection.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(selection.torch.cuda, "get_device_capability", lambda *args, **kwargs: capability)
    monkeypatch.setattr(selection, "flash_kernel", lambda *args, **kwargs: probe and _raise(probe))
    return selection._detect_attention_impl()


def _fa4_absent(monkeypatch):
    assert _detect_attention(monkeypatch, (10, 0), ImportError("absent")) == "flash_attention_2"


def _fa4_broken(monkeypatch):
    assert _detect_attention(monkeypatch, (10, 0), RuntimeError("cutlass dsl mismatch")) == "flash_attention_2"


def _attention_below_sm80(monkeypatch):
    assert _detect_attention(monkeypatch, (7, 5)) == "sdpa"


def _no_recompute_plan(monkeypatch):
    model = nn.Linear(2, 2)
    model.config = SimpleNamespace(num_hidden_layers=4)
    training = SimpleNamespace(
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs=None,
        torch_compile=False,
        auto_find_batch_size=False,
        max_length=512,
    )
    trainer = SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False)
    parallelism = SimpleNamespace(pp_size=1)
    assert plan_callback.build_recompute_plan_callback(training, model, parallelism, trainer) is None


def _adamw_one_tensor_per_launch(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (8, 0))
    assert adamw_bf16._tensors_per_launch.__wrapped__(torch.device("cuda", 0)) == 1


def _muon_without_its_kernels(monkeypatch):
    build_muon_optimizer(nn.Linear(4, 4, bias=False).to(torch.bfloat16))


def _python_tokenizer(monkeypatch):
    tokenizer = SimpleNamespace(is_fast=False, name_or_path="tiny")
    assert resolve_tokenizer_backend(tokenizer, "hf") is tokenizer


# kind -> (expected, trigger)
_PATHS = {
    "kernel-off:the-Gluon-kernels": (False, _kernel_warm_up_raises),
    "gluon-off:gpu": (True, _gluon_off_hopper),
    "kernel-warmup-share:warm_failing_once": (False, _split_warm_up_raises),
    "quack-missing": (False, _quack_missing),
    "quack-expert-ffn-off:gpu": (True, _quack_off_hopper),
    "mxfp8-off:gpu": (True, _mxfp8_off_hopper),
    "activation-probe-raised": (False, _activation_probe_raises),
    "nemotron-h-experts-not-relu2": (False, _nemotron_h_experts_not_relu2),
    "lowp-quantization-eager": (False, _lowp_compile_raises),
    "graph-eager:_Block:warmup-raised": (False, _capture_warm_up_raises),
    "graph-eager:_Block:first-calls-differ": (False, _first_two_calls_differ),
    "graph-eager:_Block:dropped-past-budget": (False, _recompute_free_capture_dropped),
    "graph-eager:_Block:backward-capture-failed": (False, _backward_capture_failed),
    "graph-eager:_Block:zero-copy-busy": (False, _zero_copy_buffer_busy),
    "ep-cpu-agree-off:no-gloo": (True, _cpu_agree_without_gloo),
    "ep-cpu-agree-off:subgroup": (True, _cpu_agree_on_a_subgroup),
    "ep-cpu-agree-failed": (False, _cpu_agree_build_fails),
    "hopper-relu2-off:gpu": (True, _hopper_relu2_off_blackwell),
    "graph-eager:_Block:its-checkpoint-takes-more-than-the-hidden-state": (
        True,
        _checkpoint_takes_more_than_the_hidden_state,
    ),
    "graph-eager:SimpleNamespace:refused-block": (True, _moe_block_refused),
    "graph-eager:SimpleNamespace:ranks-disagree": (True, _moe_ranks_disagree),
    "graph-eager:SimpleNamespace:over-sync-free-budget": (True, _moe_past_the_budget),
    "graph-eager:SimpleNamespace:tokens-differ-across-ranks": (True, _moe_tokens_differ),
    "sync-free-off:gpu": (True, _sync_free_off_hopper),
    "sync-free-budget:no-quack-ffn": (True, _budget_without_quack),
    "sync-free-budget:small-device": (True, _budget_on_a_small_device),
    "sync-free-budget:memory-share": (True, _budget_past_the_memory_share),
    "sync-free-over-budget": (True, _dispatch_past_the_budget),
    "mxfp8-experts-off:rows": (True, _expert_rows_below_the_mxfp8_threshold),
    "deepep-destroy-failed": (False, _deepep_destroy_raises),
    "deepep-num-sms-default": (False, _deepep_sm_count_divides_by_zero),
    "ep-no-moe-layers": (False, _no_moe_layer_to_patch),
    "nvlink-domain-per-node": (False, _non_positive_nvlink_domain),
    "mxfp8-mamba-off:edge-layer": (True, _edge_mamba_layer),
    "mxfp8-projections-off:tokens": (True, _projections_below_the_token_threshold),
    "mxfp8-projections-off:shape": (True, _projections_the_gemm_does_not_take),
    "mamba-scan-torch": (True, _mamba_scan_off_triton),
    "attention-fa2:flash_attention_4-missing": (True, _fa4_absent),
    "attention-fa2:flash_attention_4-broken": (False, _fa4_broken),
    "attention-sdpa:gpu": (True, _attention_below_sm80),
    "recompute-plan-none": (True, _no_recompute_plan),
    "adamw-bf16-per-tensor": (True, _adamw_one_tensor_per_launch),
    "muon-torch-newton-schulz": (False, _muon_without_its_kernels),
    "tokenizer-python-backend": (False, _python_tokenizer),
}


@pytest.mark.parametrize("kind", sorted(_PATHS))
def test_each_fallback_path_logs_its_line_once_and_reaches_the_summary(kind, monkeypatch, caplog):
    expected, trigger = _PATHS[kind]
    verdict = "expected" if expected else "UNEXPECTED"
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        trigger(monkeypatch)
        trigger(monkeypatch)
    lines = [line for line in _fallback_lines(caplog) if f" {kind} on rank " in line.getMessage()]
    assert len(lines) == 1, f"{kind} logged {len(lines)} lines over two takes"
    assert lines[0].getMessage().startswith(f"{PREFIX} {verdict} {kind} on rank 0: ")
    assert lines[0].levelno == (logging.INFO if expected else logging.WARNING)
    tally = fallbacks.taken_fallbacks()[kind]
    assert (tally.expected, tally.count) == (expected, 2)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        log_fallback_summary([fallbacks.taken_fallbacks()])
    summary = [line.getMessage() for line in _fallback_lines(caplog)]
    assert any(line.startswith(f"{PREFIX} summary {verdict} {kind}: 2 times on 1/1 ranks; ") for line in summary), (
        summary
    )


def test_an_unchecked_layer_whose_first_call_capture_is_refused_says_so_once(monkeypatch, caplog):
    """The recompute plan's first-call capture (run_unchecked's capture_at=1) reports its refusal like the checkpoint's
    second-call one, and later calls run eagerly without a second line."""
    with caplog.at_level(logging.INFO, logger=fallbacks.__name__):
        _unchecked_first_call_capture_refused(monkeypatch)
    (line,) = _fallback_lines(caplog)
    assert line.getMessage().startswith(f"{PREFIX} UNEXPECTED graph-eager:_Block:warmup-raised on rank 0: ")


def test_strict_mode_fails_a_kernel_warm_up_under_the_fallback_switch(monkeypatch):
    """With ``FALL_BACK`` on, a kernel family a warm-up turns off is unexpected, so strict mode raises before it goes
    off."""
    monkeypatch.setattr(fallbacks, "STRICT", True)
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", True)
    disabled = []
    with pytest.raises(FallbackError, match="kernel-off:the-quack-expert-FFN") as raised:
        gpu_fallback.warm_or_fall_back(
            lambda: _raise(RuntimeError("ptxas fatal")), lambda: disabled.append(True), "the quack expert FFN"
        )
    assert not disabled and isinstance(raised.value.__context__, RuntimeError)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
