# SPDX-License-Identifier: Apache-2.0
"""TP4 IQ2R prefill experiment with a single explicit MoE + input norm boundary."""

from functools import lru_cache
import logging
import os

import torch
import triton
import triton.language as tl

from aiter import QuantType, dtypes, get_hip_quant, rmsnorm2d_fwd_with_add
from aiter.dist.parallel_state import get_tp_group
from atom.config import get_current_atom_config
from atom.model_ops.module_dispatch_ops import maybe_dual_stream_forward
from atom.utils.custom_register import direct_register_custom_op

logger = logging.getLogger("atom")
_PARTS = {8192: (2048, 4096, 2048), 16384: (2048, 6144, 6144, 2048)}


@triton.jit
def _copy(source, target, indices, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    slab = pid // (32768 // BLOCK)
    chunk = pid % (32768 // BLOCK)
    j = chunk * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(indices + slab)
    tl.store(target + slab * 32768 + j, tl.load(source + src * 32768 + j))


def _reorder(x, y, order):
    _copy[(order.numel() * 16,)](x, y, order, BLOCK=2048, num_warps=4)


def _slots(rows):
    # Forty-eight channels, four ranks, six repeating rings. One slot
    # describes a 64 KiB slab. Above 96 MiB, each channel takes two turns.
    assert rows in (2048, 3072, 4096, 5120, 6144, 8192, 16384)
    return [
        (channel % 6, rank)
        for channel in range(48)
        for _ in range(2 if rows == 16384 else 1)
        for rank in range(4)
        for _ in range(min(rows, 8192) // 1024)
    ]


def _plan(rows, device):
    full = _slots(rows)
    items = []
    lo = 0
    for n in _PARTS[rows]:
        part = slice(lo, lo + n)
        a = full[lo * 3 // 16 : (lo + n) * 3 // 16]
        b = _slots(n)
        assert len(b) == n * 6144 // 32768 and sorted(a) == sorted(b)
        fwd, rev = [0] * len(a), [0] * len(a)
        for i, j in zip(sorted(range(len(a)), key=a.__getitem__),
                        sorted(range(len(b)), key=b.__getitem__)):
            fwd[j], rev[i] = i, j
        items.append((part, torch.tensor(fwd, dtype=torch.int32, device=device),
                      torch.tensor(rev, dtype=torch.int32, device=device)))
        lo += n
    return items


class _Pipeline:
    """One pipeline per communicator, used only by consecutive TP-only layers."""

    def __init__(self, dc, device):
        self.comm = dc.pynccl_comm
        self.work = torch.cuda.Stream(device=device)
        self.reduce = torch.cuda.Stream(device=device, priority=-1)
        self.plans = {}
        if self.comm is None or self.comm.disabled or self.comm.world_size != 4:
            return
        # Probe the live communicator. These cancellation inputs distinguish
        # the 15 binary reduction trees in BF16 and the same trees in FP32.
        a, b = 134217728.0, 256.0
        signals = ((a, -a, 1, .25), (1, .25, a, -a), (b, .25, -b, .25),
                   (-b, 1, .25, b), (a, 1, -a, .25), (1, a, -a, .25))
        for rows in _PARTS:
            plan = _plan(rows, device)
            x = torch.empty((rows, 6144), dtype=torch.bfloat16, device=device)
            y, tx, rx = (torch.empty_like(x) for _ in range(3))
            good = torch.ones((), dtype=torch.bool, device=device)
            gen = torch.Generator(device=device).manual_seed(4101 + self.comm.rank)
            for v in (*signals, None):
                if v is None:
                    x.normal_(generator=gen)
                else:
                    x.fill_(v[self.comm.rank])
                expected = dc.all_reduce(x)
                for part, fwd, rev in plan:
                    _reorder(x[part], tx[part], fwd)
                    self.comm.all_reduce(tx[part], rx[part])
                    _reorder(rx[part], y[part], rev)
                good.logical_and_((expected == y).all())
            # Every rank takes the same branch, even on an unsupported topology.
            votes = self.comm.all_reduce(good.float().reshape(1))
            ok = votes.item() == 4
            if ok:
                self.plans[rows] = plan
            logger.info("IQ2R prefill RCCL rank %d rows %d order check %s",
                        self.comm.rank, rows, ok)

    def run(self, mlp, x, residual, post_weight, eps, plan, validate):
        from atom.model_ops.topK import rocm_aiter_grouped_topk
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        layer = mlp.experts
        method = layer.quant_method
        parent = torch.cuda.current_stream()
        side = mlp.alt_stream
        y, tx, rx, reduced_x, norm, res = (torch.empty_like(x) for _ in range(6))
        valid = pass_scheduled_tokens_gpu(len(x))
        streams = self.work, self.reduce
        for stream in streams:
            stream.wait_stream(parent)
        ready = {}
        prev = []
        output = torch.empty_like(x)
        if validate:
            local = output
            logits_check = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
            shared_check = torch.empty_like(x)
            all_w = torch.empty((len(x), 8), device=x.device, dtype=torch.float32)
            all_ids = torch.empty_like(all_w, dtype=torch.int32)
            self.work.wait_stream(parent)
        with torch.cuda.stream(self.work):
            norm.zero_()

        def inbound(i):
            part, fwd, rev = plan[i]
            with torch.cuda.stream(self.reduce):
                _reorder(x[part], tx[part], fwd)
                self.comm.all_reduce(tx[part], rx[part])
                _reorder(rx[part], reduced_x[part], rev)
                ready[i] = self.reduce.record_event()

        def outbound(i):
            part, fwd, rev = plan[i]
            with torch.cuda.stream(self.reduce):
                self.reduce.wait_event(prev[i])
                _reorder(output[part], tx[part], fwd)
                self.comm.all_reduce(tx[part], rx[part])
                _reorder(rx[part], y[part], rev)

        # Reuse a slab only after its input reduction and the local MoE have
        # completed. An input-ready event never includes a future output.
        lead = 2
        assert len(plan) >= lead
        for i in range(lead):
            inbound(i)
        for i, (part, fwd, rev) in enumerate(plan):
            with torch.cuda.stream(self.work):
                self.work.wait_event(ready[i])
                h = norm[part]
                rmsnorm2d_fwd_with_add(h, reduced_x[part], residual[part], res[part],
                                       post_weight, eps, False, 0)
                side.wait_stream(self.work)
                with torch.cuda.stream(side):
                    shared = mlp.shared_experts(h)
                    shared_ready = side.record_event()
                # A different row count may change the matmul reduction order.
                # Always use the full gate geometry and consume only ready rows.
                scores = (mlp.gate(norm) if mlp.router_dtype is None else
                          mlp.gate(norm, otype=mlp.router_dtype))[part]
                scores = layer._routing_logits(h, scores)
                rows = None if valid is None else (valid - part.start).clamp(0, len(h))
                w, ids = rocm_aiter_grouped_topk(
                    hidden_states=h, gating_output=scores, topk=layer.top_k,
                    renormalize=layer.renormalize, num_expert_group=layer.num_expert_group,
                    topk_group=layer.topk_group, scoring_func=layer.scoring_func,
                    e_score_correction_bias=layer.e_score_correction_bias,
                    num_fused_shared_experts=layer.num_fused_shared_experts,
                    routed_scaling_factor=layer.routed_scaling_factor, num_valid_rows=rows,
                )
                w, ids = method.place_experts(layer, w, ids, False)
                method.apply(
                    layer=layer, x=h, topk_weights=w, topk_ids=ids,
                    activation=layer.activation, shared_add=shared, shared_ready=shared_ready,
                    output=output[part],
                )
                if validate:
                    logits_check[part].copy_(scores)
                    shared_check[part].copy_(shared)
                    all_w[part].copy_(w)
                    all_ids[part].copy_(ids)
                side.wait_stream(self.work)
                prev.append(self.work.record_event())
            outbound(i)
            if i + lead < len(plan):
                inbound(i + lead)
        parent.wait_stream(self.reduce)
        if validate:
            return y, res, (reduced_x, norm, res, logits_check, all_w, all_ids, shared_check, local)
        return y, res, None


@lru_cache(maxsize=2)
def _pipeline(dc, device):
    return _Pipeline(dc, device)


def _normal(dc, x, residual, weight, eps, emit):
    result = dc.fused_allreduce_rmsnorm_quant(x.contiguous(), residual, weight, eps, emit_bf16=emit)
    return result if emit else (*result, x.new_empty((0,)))


def _finish(y, residual, weight, eps, emit):
    norm = torch.empty_like(y)
    res = torch.empty_like(y)
    rmsnorm2d_fwd_with_add(norm, y, residual, res, weight, eps, False, 0)
    q, scale = get_hip_quant(QuantType.per_Token)(norm, quant_dtype=dtypes.fp8)
    return q, res, scale, norm if emit else norm.new_empty((0,))


def iq2r_moe_next_norm(
    x: torch.Tensor, residual: torch.Tensor, post_weight: torch.Tensor, post_eps: float,
    weight: torch.Tensor, eps: float, prefix: str, emit: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dc = get_tp_group().device_communicator
    layer = get_current_atom_config().compilation_config.static_forward_context[prefix]
    if (len(x) in _PARTS and x.dtype == torch.bfloat16 and x.is_contiguous()
            and not torch.cuda.is_current_stream_capturing()
            and layer.experts.balance_router_logits is None
            and layer.experts.custom_routing_function is None
            and layer.experts.use_grouped_topk):
        pipeline = _pipeline(dc, x.device)
        plan = pipeline.plans.get(len(x))
        if plan is not None:
            validate = os.environ.get("ATOM_IQ2R_VALIDATE_OVERLAP") == "1"
            reduced, res, debug = pipeline.run(layer, x, residual, post_weight, post_eps, plan, validate)
            result = _finish(reduced, res, weight, eps, emit)
            if validate:
                # Validation mode always passes the original result forward.
                # Measure no latencies until every layer and rank agrees.
                h, r = dc.fused_allreduce_rmsnorm(x.contiguous(), residual, post_weight, post_eps)
                scores = layer.gate(h) if layer.router_dtype is None else layer.gate(h, otype=layer.router_dtype)
                scores = layer.experts._routing_logits(h, scores)
                method = layer.experts.quant_method
                w, ids = method.select_experts(layer.experts, h, scores)
                w, ids = method.place_experts(layer.experts, w, ids, False)
                shared = layer.shared_experts(h)
                local = maybe_dual_stream_forward(h, prefix)
                reference = _normal(dc, local, r, weight, eps, emit)
                baseline = (dc.all_reduce(x), h, r, scores, w, ids, shared, local,
                            dc.all_reduce(local), *reference)
                trial = (*debug, reduced, *result)
                keys = ("incoming", "norm", "residual", "router", "weights", "ids",
                        "shared", "local", "outgoing", "fp8", "residual2", "scale", "mirror")
                diffs = {}
                for key, a, b in zip(keys, trial, baseline, strict=True):
                    if a.dtype != b.dtype or a.shape != b.shape:
                        diffs[key] = -1
                    elif not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        diffs[key] = int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())
                if diffs:
                    logger.info("IQ2R overlap mismatch %s M%d %s", prefix, len(x), diffs)
                else:
                    logger.info("IQ2R overlap exact %s M%d", prefix, len(x))
                return reference
            return result
    h, res = dc.fused_allreduce_rmsnorm(x.contiguous(), residual, post_weight, post_eps)
    return _normal(dc, maybe_dual_stream_forward(h, prefix), res, weight, eps, emit)


def _fake(x, residual, post_weight, post_eps, weight, eps, prefix, emit):
    return (torch.empty_like(x, dtype=dtypes.fp8), torch.empty_like(residual),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
            torch.empty_like(x) if emit else x.new_empty((0,)))


direct_register_custom_op(
    op_name="iq2r_moe_next_norm", op_func=iq2r_moe_next_norm,
    mutates_args=(), fake_impl=_fake, tags=(torch.Tag.needs_fixed_stride_order,),
)
