#!/usr/bin/env python
"""The input embedding served vocab-parallel from its FSDP2 shards (``HALO_VOCAB_PARALLEL_EMBED``) on gloo ranks: the
forward bit for bit with ``F.embedding`` on the whole table, padded ranks and the no-grad path included; the gradient
one rounding from the exact fp64 sum and a bf16 step from FSDP2's dense reduce, deterministic, accumulating over
backwards and no-sync microsteps, untouched and padding rows zero; the group never gathered; every refusal; and a tiny
Nemotron-H under ``apply_fsdp2_per_layer`` with the knob on against off, through an optimizer step and a resume."""

import datetime
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Replicate, distribute_tensor
from torch.utils._pytree import tree_map

from halo.distributed import vocab_parallel_embedding
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.distributed.vocab_parallel_embedding import (
    find_vocab_parallel_embedding,
    install_vocab_parallel_embedding,
    is_vocab_parallel_group,
)
from halo.fallbacks import taken_fallbacks
from halo.models.introspection.module_tree import input_embedding_backbone
from halo.models.mtp.head import MtpHeadChain
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_BF16 = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
_FP32 = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
_HIDDEN = 8
_PAD = 3
_BUDGET = 12
_TIMEOUT = datetime.timedelta(seconds=120)
# One bf16 ulp is 2**-8 to 2**-7 of a value's magnitude.
_BF16_ULP = 2.0**-7
_KIND = "vocab-parallel-embed"


class _Backbone(nn.Module):
    def __init__(self, vocab: int, **options):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, _HIDDEN, padding_idx=_PAD, **options)
        self.norm = nn.Parameter(torch.linspace(0.5, 1.5, _HIDDEN))
        self.proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)

    def forward(self, ids):
        return self.proj(torch.tanh(self.embed_tokens(ids) * self.norm))


class _Model(nn.Module):
    """An embedding beside a norm-like vector under one backbone, as a decoder backbone's group holds them."""

    def __init__(self, vocab: int, **options):
        super().__init__()
        self.backbone = _Backbone(vocab, **options)
        self.head = nn.Linear(_HIDDEN, vocab, bias=False)

    def get_input_embeddings(self):
        return self.backbone.embed_tokens

    def get_output_embeddings(self):
        return self.head

    def forward(self, ids):
        return self.head(self.backbone(ids))


class _MtpHead(MtpHeadChain, nn.Module):
    pass


def _model(vocab: int, mesh, *, served: bool, policy=_BF16, dtype=torch.bfloat16) -> _Model:
    """Wrapped in ``apply_fsdp2_per_layer``'s order: the served embedding alone, then its backbone, then the root."""
    torch.manual_seed(0)
    model = _Model(vocab).to(dtype)
    if served:
        embedding = find_vocab_parallel_embedding(model, model.backbone, mesh, policy, IdentityParamSet(), _BUDGET)
        assert embedding is model.backbone.embed_tokens
        fully_shard(embedding, mesh=mesh, mp_policy=policy)
        install_vocab_parallel_embedding(embedding, mesh, _BUDGET)
    fully_shard(model.backbone, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    return model


def _step(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    logits = model(ids)
    loss = (logits.float() * torch.linspace(-1.0, 1.0, logits.numel()).view_as(logits)).sum()
    loss.backward()
    return logits


def _embedding_grad(model: nn.Module) -> torch.Tensor:
    return model.get_input_embeddings().weight.grad.to_local()


def _assert_never_gathered(model: nn.Module) -> None:
    embedding = model.get_input_embeddings()
    group = embedding._get_fsdp_state()._fsdp_param_group
    (fsdp_param,) = group.fsdp_params
    assert is_vocab_parallel_group(group) and group.is_sharded
    assert not hasattr(fsdp_param, "_unsharded_param"), "the served embedding was all-gathered"
    assert embedding.weight is fsdp_param.sharded_param
    with pytest.raises(RuntimeError, match="never all-gathered"):
        embedding.unshard()


def _capture_output_grads(module: nn.Module) -> list[torch.Tensor]:
    """The gradients reaching ``module``'s outputs, in backward order."""
    grads: list[torch.Tensor] = []

    def hook(_module, _args, output):
        if output.requires_grad:
            output.register_hook(grads.append)

    module.register_forward_hook(hook)
    return grads


def _exact_shard_grad(module: nn.Embedding, ids: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """COLLECTIVE: this rank's rows of ``module``'s averaged gradient over every rank's tokens, in fp64."""
    world, rank = dist.get_world_size(), dist.get_rank()
    gathered: list = [None] * world
    dist.all_gather_object(gathered, (ids.reshape(-1), grad.reshape(ids.numel(), grad.shape[-1]).double()))
    table = torch.zeros(module.num_embeddings, grad.shape[-1], dtype=torch.float64)
    for rank_ids, rank_grad in gathered:
        table.index_add_(0, rank_ids, rank_grad)
    if module.padding_idx is not None:
        table[module.padding_idx] = 0
    rows = module.num_embeddings // world
    return table[rank * rows : (rank + 1) * rows] / world


def _assert_rounded(ours: torch.Tensor, exact: torch.Tensor, what: str, scale: torch.Tensor | None = None) -> None:
    """``ours`` one rounding to its dtype from the exact gradient: half a bf16 ulp, at most 2**-8 of the magnitude
    (``scale``, the exact value's unless given, sums the magnitudes of several roundings); fp32 sums stay within a few
    units of 2**-24 of the largest value."""
    error = (ours.double() - exact).abs()
    scale = exact.abs() if scale is None else scale
    bound = _BF16_ULP / 2 * scale if ours.dtype == torch.bfloat16 else 1e-6 * (scale + scale.max())
    assert bool((error <= bound).all()), (what, float((error - bound).max()))


def _assert_near_dense(ours: torch.Tensor, dense: torch.Tensor, exact: torch.Tensor, what: str) -> None:
    """Gloo's dense reference rounds every bf16 add of the CPU embedding backward, so it sits several ulps from the
    exact sum where ours is one rounding away; both agree to a bf16 step of the row's largest value, as FSDP2's math."""
    bound = 4 * _BF16_ULP * exact.abs().amax(dim=1, keepdim=True) + 1e-12
    assert bool(((ours.double() - dense.double()).abs() <= bound).all()), what


def _compare_worker(
    rank: int, world: int, vocab: int, ids_per_rank: list[list[int]], dtype: torch.dtype, policy
) -> None:
    vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = True
    mesh = init_device_mesh("cpu", (world,))
    ids = torch.tensor(ids_per_rank[rank], dtype=torch.long).view(1, -1)
    dense, served, again = (_model(vocab, mesh, served=s, policy=policy, dtype=dtype) for s in (False, True, True))
    table = served.get_input_embeddings().weight.full_tensor()
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            looked_up = served.get_input_embeddings()(ids)
            assert torch.equal(looked_up, F.embedding(ids, table.to(policy.param_dtype))), grad
    with torch.no_grad():
        assert torch.equal(served(ids), dense(ids)), "the no-grad forward"
    output_grads = _capture_output_grads(served.get_input_embeddings())
    logits = [_step(model, ids) for model in (dense, served, again)]
    assert torch.equal(logits[1], logits[0]) and torch.equal(logits[2], logits[0])
    ours, theirs = _embedding_grad(served), _embedding_grad(dense)
    exact = _exact_shard_grad(served.get_input_embeddings(), ids, output_grads[0])
    _assert_rounded(ours, exact, "embedding gradient")
    _assert_near_dense(ours, theirs, exact, "embedding gradient against the dense reduce")
    assert torch.equal(ours, _embedding_grad(again)), "two runs differ"
    rows = ours.shape[0]
    touched = {i - rank * rows for batch in ids_per_rank for i in batch if rank * rows <= i < (rank + 1) * rows}
    untouched = torch.ones(rows, dtype=torch.bool)
    untouched[sorted(touched)] = False
    assert bool((ours[untouched] == 0).all()) and bool(ours[sorted(touched - {_PAD})].abs().sum() > 0)
    if rank * rows <= _PAD < (rank + 1) * rows:
        assert bool((ours[_PAD - rank * rows] == 0).all()), "the padding row took a gradient"
    if world == 2:
        theirs_by_name = dict(dense.named_parameters())
        for name, param in served.named_parameters():
            if param is not served.get_input_embeddings().weight:
                assert torch.equal(param.grad.to_local(), theirs_by_name[name].grad.to_local()), name
    # A second backward of the same tokens adds into the sharded gradient, which doubles exactly.
    first = ours.clone()
    _step(served, ids)
    assert torch.equal(_embedding_grad(served), first * 2), "accumulated gradient"
    _assert_never_gathered(served)


@pytest.mark.parametrize(
    ("world", "vocab", "ids_per_rank"),
    [
        # Rows 1 and 25 on both ranks, the padding row among the tokens, each rank in both shards; 7 and 6 of 12 tokens.
        (2, 48, [[1, 5, 5, 25, 3, 30, 1], [25, 1, 2, 40, 3, 47]]),
        # Rank 2 takes no token; rows 2 and 17 on three ranks.
        (4, 64, [[1, 2, 2, 17, 33, 49, 3], [2, 17, 18, 34, 50, 1], [], [2, 3, 60, 48, 17, 2, 2, 2, 2, 2, 2, 63]]),
        (8, 64, [[8 * r + 1, 2, 63 - r, 3] for r in range(8)]),
    ],
)
@pytest.mark.parametrize(
    ("dtype", "policy"),
    [(torch.bfloat16, _BF16), (torch.float32, _FP32), (torch.float32, _BF16)],
    ids=["bf16", "fp32", "fp32_master_bf16_compute"],
)
def test_forward_bitwise_gradient_within_rounding(world, vocab, ids_per_rank, dtype, policy):
    run_gloo_ranks(_compare_worker, world, world, vocab, ids_per_rank, dtype, policy, pg_timeout=_TIMEOUT)


def _microstep_worker(rank: int) -> None:
    vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = True
    mesh = init_device_mesh("cpu", (2,))
    served = _model(16, mesh, served=True)
    output_grads = _capture_output_grads(served.get_input_embeddings())
    steps = [[[1, 2, 9], [2, 9, 15]], [[4, 9, 3], [9, 1]]]
    exacts = []
    for sync, ids_per_rank in zip((False, True), steps, strict=True):
        ids = torch.tensor(ids_per_rank[rank]).view(1, -1)
        served.set_requires_gradient_sync(sync)
        _step(served, ids)
        exacts.append(_exact_shard_grad(served.get_input_embeddings(), ids, output_grads[-1]))
    # Reduced in each backward: each rounds into the bf16 sharded gradient, where FSDP2 accumulates in fp32.
    total = exacts[0] + exacts[1]
    scale = exacts[0].abs() + exacts[1].abs() + total.abs()
    _assert_rounded(_embedding_grad(served), total, "no-sync then sync", scale)
    with pytest.raises(ValueError, match="past the run's declared"):
        served.get_input_embeddings()(torch.zeros(1, _BUDGET + 1, dtype=torch.long))
    _assert_never_gathered(served)


def test_no_sync_microsteps_reduce_and_an_overlong_forward_raises():
    run_gloo_ranks(_microstep_worker, 2, pg_timeout=_TIMEOUT)


def _refusals(mesh) -> dict[str, tuple]:
    """Per refusal, the ``find_vocab_parallel_embedding`` arguments past the model and the model."""

    def built(edit=lambda model: None, **options) -> _Model:
        torch.manual_seed(0)
        model = _Model(16, **options)
        edit(model)
        return model

    def tie(model):
        model.head.weight = model.backbone.embed_tokens.weight

    def replicate(model):
        weight = model.backbone.embed_tokens.weight
        model.backbone.embed_tokens.weight = nn.Parameter(distribute_tensor(weight.detach(), mesh, [Replicate()]))

    fp16 = mixed_precision_policy(torch.float16, fp32_reduce=False, cast_forward_inputs=True)
    plain = built()
    return {
        "shares its weight": (built(tie), {}),
        "MTP head": (built(lambda model: setattr(model, "mtp", _MtpHead())), {}),
        "multimodal": (built(lambda model: setattr(model, "config", SimpleNamespace(vision_config={}))), {}),
        "frequency-scaled": (built(scale_grad_by_freq=True), {}),
        "renormed": (built(max_norm=1.0), {}),
        "sparse": (built(sparse=True), {}),
        "frozen": (built(lambda model: model.backbone.embed_tokens.weight.requires_grad_(False)), {}),
        "DTensor": (built(replicate), {}),
        "outside": (built(), {"embed_backbone": plain.backbone.proj}),
        "split evenly": (_Model(15), {}),
        "undeclared": (built(), {"forward_tokens": 0}),
        "past": (built(), {"forward_tokens": vocab_parallel_embedding.VOCAB_PARALLEL_EMBED_MAX_TOKENS + 1}),
        "leaves the weight out": (plain, {"ignored_params": IdentityParamSet([plain.backbone.embed_tokens.weight])}),
        "divide factors": (built(), {"mp_policy": fp16}),
    }


def _find(model: _Model, mesh, **overrides) -> nn.Module | None:
    arguments = {
        "embed_backbone": model.backbone,
        "dp_mesh": mesh,
        "mp_policy": _BF16,
        "ignored_params": IdentityParamSet(),
        "forward_tokens": _BUDGET,
    } | overrides
    return find_vocab_parallel_embedding(model, **arguments)


def _refused_count() -> int:
    tally = taken_fallbacks().get(_KIND)
    return 0 if tally is None else tally.count


def _refusal_worker(rank: int) -> None:
    mesh = init_device_mesh("cpu", (2,))
    vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = False
    assert _find(_Model(16), mesh) is None and _refused_count() == 0, "the knob off logs nothing"
    vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = True
    for word, (model, overrides) in _refusals(mesh).items():
        before = _refused_count()
        assert _find(model, mesh, **overrides) is None, word
        assert _refused_count() == before + 1, word
        arguments = {"embed_backbone": model.backbone, "dp_mesh": mesh, "mp_policy": _BF16} | overrides
        reason = vocab_parallel_embedding._refusal(
            model,
            model.get_input_embeddings(),
            arguments["embed_backbone"],
            arguments["dp_mesh"],
            arguments["mp_policy"],
            arguments.get("ignored_params", IdentityParamSet()),
            arguments.get("forward_tokens", _BUDGET),
        )
        assert word in reason, (word, reason)
    assert taken_fallbacks()[_KIND].expected
    assert _find(_Model(16), mesh) is not None


def test_every_refusal_keeps_the_dense_path():
    run_gloo_ranks(_refusal_worker, 2, pg_timeout=_TIMEOUT)


def _mesh_refusal_worker(rank: int) -> None:
    vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = True
    world = torch.distributed.get_world_size()
    shape = (2, 2) if world == 4 else (1,)
    mesh = init_device_mesh("cpu", shape, mesh_dim_names=("replicate", "shard")[-len(shape) :])
    model = _Model(16)
    assert _find(model, mesh) is None
    reason = vocab_parallel_embedding._refusal(
        model, model.get_input_embeddings(), model.backbone, mesh, _BF16, IdentityParamSet(), _BUDGET
    )
    assert ("HSDP" if world == 4 else "one data-parallel rank") in reason, reason
    if world == 4:
        reason = vocab_parallel_embedding._refusal(
            model, model.get_input_embeddings(), model.backbone, mesh["shard"], _BF16, IdentityParamSet(), _BUDGET
        )
        assert "holds 2 of 4 ranks" in reason, reason


@pytest.mark.parametrize("world", [1, 4])
def test_hsdp_one_rank_and_a_partial_mesh_are_refused(world):
    run_gloo_ranks(_mesh_refusal_worker, world, pg_timeout=_TIMEOUT)


def _nemotron(served: bool, mesh) -> tuple[nn.Module, int]:
    vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = served
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(torch.bfloat16).train()
    groups = apply_fsdp2_per_layer(model, mesh, _BF16, False, IdentityParamSet(), forward_tokens=8)
    return model, groups


def _clone(value):
    return value.clone() if isinstance(value, torch.Tensor) else value


def _nemotron_worker(rank: int) -> None:
    mesh = init_device_mesh("cpu", (2,))
    (dense, dense_groups), (served, served_groups) = _nemotron(False, mesh), _nemotron(True, mesh)
    assert served_groups == dense_groups + 1
    weight = served.get_input_embeddings().weight
    # The backbone's group keeps the final norm alone.
    (backbone_param,) = input_embedding_backbone(served)._get_fsdp_state()._fsdp_param_group.fsdp_params
    assert backbone_param.sharded_param is not weight and backbone_param.sharded_param.ndim == 1
    ids = torch.tensor([[3, 9, 70, 9, 100, 3, 64, 1], [9, 3, 127, 5, 64, 70, 2, 2]][rank]).view(1, -1)
    output_grads = _capture_output_grads(served.get_input_embeddings())
    outputs = [model(input_ids=ids, labels=ids, use_cache=False) for model in (dense, served)]
    assert torch.equal(outputs[1].logits, outputs[0].logits) and torch.equal(outputs[1].loss, outputs[0].loss)
    for output in outputs:
        output.loss.backward()
    for (name, ours), theirs in zip(served.named_parameters(), dense.parameters(), strict=True):
        if ours is weight:
            exact = _exact_shard_grad(served.get_input_embeddings(), ids, output_grads[0])
            _assert_rounded(ours.grad.to_local(), exact, name)
            _assert_near_dense(ours.grad.to_local(), theirs.grad.to_local(), exact, name)
        else:
            assert torch.equal(ours.grad.to_local(), theirs.grad.to_local()), name
    optimizer = torch.optim.AdamW(served.parameters(), lr=1e-2, foreach=False)
    optimizer.step()
    optimizer.zero_grad()
    _assert_never_gathered(served)
    # Copies, as a save writes them: the optimizer's load keeps a tensor that needs no cast as it is.
    model_state = tree_map(_clone, get_model_state_dict(served))
    optimizer_state = tree_map(_clone, get_optimizer_state_dict(served, optimizer))
    # A fresh served run takes the state as a resume does, and its next step's loss and update match.
    resumed, _ = _nemotron(True, mesh)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-2, foreach=False)
    set_model_state_dict(resumed, model_state)
    set_optimizer_state_dict(resumed, resumed_optimizer, optimizer_state)
    losses = []
    for model, opt in ((served, optimizer), (resumed, resumed_optimizer)):
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        opt.step()
        losses.append(loss)
    assert torch.equal(losses[0], losses[1])
    differing = [
        name
        for (name, ours), theirs in zip(resumed.named_parameters(), served.parameters(), strict=True)
        if not torch.equal(ours.to_local(), theirs.to_local())
    ]
    assert not differing, differing


def test_tiny_nemotron_h_serves_its_embedding_on_two_ranks():
    """The backbone group keeps the final norm alone; outputs and every other gradient match the dense wrap bit for
    bit, the embedding's within a bf16 ulp; a step and a state-dict resume carry on alike."""
    run_gloo_ranks(_nemotron_worker, 2, pg_timeout=_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
