# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3-Flash KDA output gate: the low-rank factor in in_proj (default) and
the folded product (ATOM_GLM5_KDA_FOLD_GATE) give the same gate."""

from types import SimpleNamespace

import torch
from import_guard import skip_if_dependency_missing

try:
    import atom.models.glm5_next as glm5_next
except ImportError as exc:
    skip_if_dependency_missing(exc, "requires full atom import env")

_HIDDEN, _LP, _RANK = 64, 32, 16  # small stand-ins for 4096, 8192, 128


def _layer(fold: bool, monkeypatch):
    """A Glm5NextKDAAttention with just the state process_weights_after_loading
    and _out_gate use; the parent's tail fusion is a no-op."""
    monkeypatch.setattr(
        glm5_next, "get_current_atom_config", lambda: SimpleNamespace(load_dummy=None)
    )
    monkeypatch.setattr(
        glm5_next.KimiKDAAttention, "process_weights_after_loading", lambda self: None
    )
    layer = object.__new__(glm5_next.Glm5NextKDAAttention)
    torch.nn.Module.__init__(layer)
    generator = torch.Generator().manual_seed(0)

    def weight(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    layer.hidden_size = _HIDDEN
    layer.local_proj_size = _LP
    layer.head_dim = _RANK
    layer.fold_gate = fold
    layer.out_gate_rows = _LP if fold else _RANK
    layer._loaded_input_shards = {0, 1, 2}
    layer.in_proj = torch.nn.Linear(_HIDDEN, 4 * _LP, bias=False)
    layer.in_proj.weight.data = weight(4 * _LP, _HIDDEN)
    layer.g_a_proj = torch.nn.Linear(_HIDDEN, _RANK, bias=False)
    layer.g_a_proj.weight.data = weight(_RANK, _HIDDEN)
    layer.g_b_proj = torch.nn.Linear(_RANK, _LP, bias=False)
    layer.g_b_proj.weight.data = weight(_LP, _RANK)
    return layer


def test_low_rank_gate_matches_the_folded_gate(monkeypatch):
    low, folded = _layer(False, monkeypatch), _layer(True, monkeypatch)
    qkv = low.in_proj.weight.data[: 3 * _LP].clone()
    g_a = low.g_a_proj.weight.data.clone()
    g_b = low.g_b_proj.weight.data.clone()
    low.process_weights_after_loading()
    folded.process_weights_after_loading()

    # in_proj: [q | k | v | g_a] (default) or [q | k | v | g_b @ g_a] (folded).
    assert torch.equal(low.in_proj.weight[: 3 * _LP], qkv)
    assert torch.equal(low.in_proj.weight[3 * _LP :], g_a)
    assert low.g_a_proj.weight.numel() == 0 and low.g_b_proj.weight.numel() > 0
    torch.testing.assert_close(folded.in_proj.weight[3 * _LP :], g_b @ g_a)
    assert folded.g_a_proj.weight.numel() == folded.g_b_proj.weight.numel() == 0

    x = torch.randn(5, _HIDDEN, generator=torch.Generator().manual_seed(1))
    gates = []
    for layer in (low, folded):
        fused = layer.in_proj(x)
        columns = fused[..., 3 * _LP : 3 * _LP + layer.out_gate_rows]
        gates.append(layer._out_gate(columns))
    torch.testing.assert_close(gates[0], gates[1], rtol=1e-5, atol=1e-5)


def test_fold_gate_env(monkeypatch):
    from atom.utils import envs

    monkeypatch.setenv("ATOM_GLM5_KDA_FOLD_GATE", "1")
    assert envs.ATOM_GLM5_KDA_FOLD_GATE
    monkeypatch.setenv("ATOM_GLM5_KDA_FOLD_GATE", "0")
    assert not envs.ATOM_GLM5_KDA_FOLD_GATE
