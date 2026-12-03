#!/usr/bin/env python
"""Which layers the scoped gradient-checkpointing enable lets replay as CUDA graphs: the blocks a family admits under
a reentrant checkpoint, never its MoE blocks or a non-reentrant checkpoint, and the same after a re-enable."""

import pytest
import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _model(use_reentrant: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model


def _graphed(model) -> list[tuple[str, bool]]:
    return [
        (type(block.mixer).__name__, getattr(block._gradient_checkpointing_func, "_graphed", False))
        for block in model.modules()
        if isinstance(block, nemotron_modeling.NemotronHBlock)
    ]


@pytest.mark.cpu
@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_admitted_blocks_take_the_graphed_checkpoint(use_reentrant):
    model = _model(use_reentrant)
    blocks = _graphed(model)
    kinds = {kind for kind, _ in blocks}
    assert {"NemotronHMamba2Mixer", "NemotronHAttention", "NemotronHMoE"} <= kinds, kinds
    for kind, graphed in blocks:
        assert graphed == (use_reentrant and kind != "NemotronHMoE"), (kind, graphed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    assert _graphed(model) == blocks, "a re-enable drops or adds the graphed checkpoint"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
