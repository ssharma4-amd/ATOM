# SPDX-License-Identifier: Apache-2.0
"""Opt-in GLM-5.3 BF16 decode gate with the gfx950 FP32 reduction order."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger("atom")
_WIDTHS = (8, 16, 32, 64, 128, 256)


@triton.jit
def _product(a, b, partials, m, MODE: tl.constexpr, STAGES: tl.constexpr):
    pid = tl.program_id(0)
    part = pid % 4
    tile = pid // 4
    row = tile // 16
    col = tile % 16
    ix = row * 16 + tl.arange(0, 16)
    iy = col * 16 + tl.arange(0, 16)
    # The reference stagger is per output tile, independent of the split.
    if MODE == 1:
        skip = col % 4
    elif MODE == 2:
        skip = row % 4
    else:
        skip = 0
    acc = tl.full((16, 16), 0.0, tl.float32)
    for j in tl.range(6, num_stages=STAGES):
        k = (skip + j) % 6 * 1024 + part * 256 + tl.arange(0, 256)
        lhs = tl.load(a + tl.minimum(m - 1, ix)[:, None] * 6144 + k[None, :])
        rhs = tl.load(b + iy[None, :] * 6144 + k[:, None])
        acc = tl.dot(lhs, rhs, acc)
    offset = (ix[:, None] + part * m) * 256 + iy[None, :]
    tl.store(partials + offset, acc, mask=ix[:, None] < m)


@triton.jit
def _finish(partials, output, stride):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.load(partials + i)
    for part in tl.static_range(1, 4):
        acc += tl.load(partials + i + part * stride)
    tl.store(output + i, acc)


def _logits(x, weight):
    m = x.shape[0]
    mode = 1 if m <= 32 else 0 if m == 64 else 2
    partials = x.new_empty((4, m, 256), dtype=torch.float32)
    output = x.new_empty((m, 256), dtype=torch.float32)
    _product[(triton.cdiv(m, 16) * 64,)](
        x,
        weight,
        partials,
        m,
        mode,
        2 if m == 256 else 3,
        num_warps=1,
        matrix_instr_nonkdim=16,
    )
    _finish[(m,)](partials, output, m * 256, num_warps=1)
    return output


class DecodeRouter:
    """Check each layer and bucket before recording its HIP graph."""

    def __init__(self, prefix, rank):
        self.prefix = prefix
        self.rank = rank
        self.checked = {}

    def __call__(self, x, gate):
        w = gate.weight
        if (
            x.ndim != 2
            or x.shape[0] not in _WIDTHS
            or x.shape[1] != 6144
            or tuple(w.shape) != (256, 6144)
            or x.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or not x.is_cuda
            or x.device != w.device
            or not x.is_contiguous()
            or not w.is_contiguous()
            or x.data_ptr() % 16
            or w.data_ptr() % 16
            or gate.bias is not None
        ):
            return None
        m = x.shape[0]
        key = (x.device, w.data_ptr(), m)
        if key not in self.checked:
            if torch.cuda.is_current_stream_capturing():
                return None
            props = torch.cuda.get_device_properties(x.device)
            if not getattr(props, "gcnArchName", "").startswith("gfx950"):
                self.checked[key] = False
                return None
            # The dispatched gate may use a different accumulation tree on
            # another runtime. Probe real weights with a private generator,
            # even when graph warmup supplied zero or padded hidden states.
            gen = torch.Generator(device=x.device).manual_seed(34576 + m)
            probe = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
            ref = gate(probe, otype=torch.float32)
            trial = _logits(probe, w)
            ok = (
                ref.dtype == torch.float32
                and bool(torch.isfinite(ref).all())
                and torch.equal(ref.view(torch.uint8), trial.view(torch.uint8))
            )
            self.checked[key] = ok
            logger.info(
                "IQ2R decode router %s rank %d rows %d check %s",
                self.prefix,
                self.rank,
                m,
                ok,
            )
        return _logits(x, w) if self.checked[key] else None
