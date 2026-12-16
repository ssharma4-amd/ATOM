# SPDX-License-Identifier: Apache-2.0
"""Partition the automatic compile cache when IQ2R dispatch changes."""

import pytest

from atom.config import QuantizationConfig


@pytest.mark.parametrize(
    "flag, default",
    [
        ("ATOM_IQ2R_FUSE_SHARED", "1"),
        ("ATOM_IQ2R_SHARED_BLOCK_FP8", "1"),
        ("ATOM_IQ2R_V5_SIGNED_GATE", "0"),
        ("ATOM_IQ2R_V5_SIGNED_DOWN", "0"),
        ("ATOM_IQ2R_V5_FUSED_ROUTER", "0"),
        ("ATOM_IQ2R_V5_DECODE_ROUTER", "0"),
        ("ATOM_IQ2R_V5_PREFILL_SHARED_ADD", "0"),
        ("ATOM_IQ2R_V5_PREFILL_OVERLAP", "0"),
        ("ATOM_IQ2R_V5_COMM_OVERLAP", "0"),
        ("ATOM_IQ2R_V5_PREFILL_GRAPHS", ""),
    ],
)
def test_iq2r_dispatch_hash(monkeypatch, flag, default):
    monkeypatch.delenv(flag, raising=False)
    plain = QuantizationConfig()
    quant = QuantizationConfig()
    quant.quant_method = "iq2r"
    baseline = quant.compute_hash()
    plain_hash = plain.compute_hash()
    assert baseline != plain_hash
    monkeypatch.setenv(flag, default)
    assert quant.compute_hash() == baseline
    monkeypatch.setenv(
        flag, "8192" if default == "" else "0" if default == "1" else "1"
    )
    assert quant.compute_hash() != baseline
    assert plain.compute_hash() == plain_hash
