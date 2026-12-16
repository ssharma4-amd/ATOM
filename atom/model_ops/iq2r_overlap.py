# SPDX-License-Identifier: Apache-2.0
"""IQ2R prefill with a single explicit MoE + input norm boundary."""

import ctypes as ct
import logging
from collections import defaultdict, deque
from functools import lru_cache
from itertools import combinations

import torch
import triton
import triton.language as tl
from aiter import QuantType, dtypes
from aiter.dist.parallel_state import get_tp_group
from aiter.ops.rmsnorm import add_rmsnorm_permuted, add_rmsnorm_permuted_fp8

from atom.config import get_current_atom_config
from atom.model_ops.module_dispatch_ops import maybe_dual_stream_forward
from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op

logger = logging.getLogger("atom")
_PARTS = {
    8192: (2048, 4096, 2048),
    **{
        m: (m // 8, 3 * m // 8, 3 * m // 8, m // 8)
        for m in (13312, 14336, 15360, 16384)
    },
}


@triton.jit
def _router_block(
    a,
    b,
    out,
    start,
    stop,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TILE: tl.constexpr,
    SEGS: tl.constexpr,
):
    by = tl.program_id(0)
    bx = tl.program_id(1)
    slots: tl.constexpr = tl.cdiv(TILE, BM)
    tile = start // TILE + by // slots
    row = (by % slots) * BM + tl.arange(0, BM)
    m = tile * TILE + row
    n = bx * BN + tl.arange(0, BN)
    valid = (row < TILE) & (m >= start) & (m < stop)
    # A partial tile duplicates a valid input row and masks the result.
    pos = tl.minimum(tl.maximum(m - start, 0), stop - start - 1)
    total = tl.full((BM, BN), 0.0, tl.float32)
    steps: tl.constexpr = 6144 // BK // SEGS
    for segment in tl.static_range(SEGS):
        partial = tl.full((BM, BN), 0.0, tl.float32)
        for k in tl.range(segment * steps, (segment + 1) * steps, num_stages=2):
            if TILE == 80:
                col = k * BK + (tile % 32) * 128
                col = tl.where(col >= 6144, col - 6144, col)
            else:
                col = k * BK
            kk = col + tl.arange(0, BK)
            x = tl.load(a + pos[:, None] * 6144 + kk[None, :])
            w = tl.load(b + n[None, :] * 6144 + kk[:, None])
            partial = tl.dot(x, w, partial)
        total += partial
    tl.store(out + (m[:, None] - start) * 256 + n[None, :], total, mask=valid[:, None])


def _partial_scores(h, weight, start, rows):
    # Match the full router's reduction order. The 8K GEMM adds four
    # FP32 partials. The 16K GEMM staggers K by the absolute 80-row tile.
    if rows == 8192:
        tile, n, splits, waves = 128, 64, 4, 2
    else:
        assert rows in (13312, 14336, 15360, 16384)
        tile, n, splits, waves = 80, 256, 1, 4
    stop = start + len(h)
    out = torch.empty((len(h), 256), dtype=torch.float32, device=h.device)
    grid = ((triton.cdiv(stop, tile) - start // tile) * triton.cdiv(tile, 32), 256 // n)
    _router_block[grid](
        h,
        weight,
        out,
        start,
        stop,
        32,
        n,
        128,
        tile,
        splits,
        num_warps=waves,
        matrix_instr_nonkdim=16,
    )
    return out


@triton.jit
def _copy(
    source, target, indices, valid, part_valid, start, length, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    slab = pid // (32768 // BLOCK)
    chunk = pid % (32768 // BLOCK)
    j = chunk * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(indices + slab)
    tl.store(target + slab * 32768 + j, tl.load(source + src * 32768 + j))
    # `valid is None` is resolved at compile time; keep it in its own `if`.
    if valid is not None:  # noqa: SIM102
        # Make the valid-row count visible at the same event as the input.
        # The scalar launch for subtract and clamp would otherwise serialize
        # the router and top-k on every slice of every layer.
        if pid == 0:
            tl.store(
                part_valid, tl.minimum(length, tl.maximum(0, tl.load(valid) - start))
            )


@triton.jit
def _copy_small(
    source, target, indices, valid, part_valid, start, length, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(indices + j // 512)
    tl.store(target + j, tl.load(source + src * 512 + j % 512))
    if valid is not None:  # noqa: SIM102 (compile-time test, see _copy)
        if pid == 0:
            tl.store(
                part_valid, tl.minimum(length, tl.maximum(0, tl.load(valid) - start))
            )


def _reorder(x, y, order, valid=None, part_valid=None, start=0):
    kernel = _copy_small if order.numel() == len(x) * 12 else _copy
    kernel[(x.numel() // 2048,)](
        x,
        y,
        order,
        valid,
        part_valid,
        start,
        len(x),
        BLOCK=2048,
        num_warps=4,
    )


def _slab(rows):
    # The second turn for uneven batches can end inside a 64 KiB slab.
    return 32768 if rows in (8192, 16384) else 512


def _slots(rows, slab):
    # Forty-eight channels with six repeating rings. Each rank transfers
    # 32 BF16 values per row per channel, in turns of at most 8192 rows.
    return [
        (channel % 6, rank)
        for channel in range(48)
        for turn in (min(rows, 8192), max(0, rows - 8192))
        for rank in range(4)
        for _ in range(turn * 32 // slab)
    ]


def _plan(rows, device):
    slab = _slab(rows)
    full = _slots(rows, slab)
    items = []
    lo = 0
    for n in _PARTS[rows]:
        part = slice(lo, lo + n)
        a = full[lo * 6144 // slab : (lo + n) * 6144 // slab]
        b = _slots(n, slab)
        assert len(a) == len(b) == n * 6144 // slab
        positions = defaultdict(deque)
        for i, key in enumerate(a):
            positions[key].append(i)
        fwd, rev = [0] * len(a), [0] * len(a)
        for j, key in enumerate(b):
            i = positions[key].popleft()
            fwd[j], rev[i] = i, j
        items.append(
            (
                part,
                torch.tensor(fwd, dtype=torch.int32, device=device),
                torch.tensor(rev, dtype=torch.int32, device=device),
            )
        )
        lo += n
    return items


def _shared_gate_config(module, rows):
    # The 2048-row gate/up GEMM can select split-K even when the full
    # request uses a single FP32 accumulation chain. Use the full shape
    # to select the block-FP8 backend before scheduling any slices.
    from aiter.ops.gemm_op_a8w8 import AITER_CONFIGS, get_CKGEMM_config

    proj = module.gate_up_proj
    if not (
        envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
        and proj.quant_type == QuantType.per_1x128
        and proj.params_dtype == dtypes.fp8
        and proj.weight.shape == (1024, 6144)
        and proj.weight_scale.dtype == torch.float32
        and proj.bias is None
        and not proj.blockscale_e8m0_scale
        and not proj.runs_bf16
        and proj.native_a8_group_rows is None
    ):
        return None
    config = get_CKGEMM_config(
        rows,
        1024,
        6144,
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE,
    )
    if (
        config is not None
        and config["libtype"] == "flydsl"
        and str(config["kernelName"]).startswith("flydsl_blockscale_8w_")
    ):
        return config
    return None


def _shared_slice(module, x, config):
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_flydsl

    proj = module.gate_up_proj
    q, scale = proj.quant_func(
        x,
        quant_dtype=proj.params_dtype,
        scale=getattr(proj, "input_scale", None),
        transpose_scale=True,
    )
    gate_up = torch.empty((len(x), 1024), device=x.device, dtype=x.dtype)
    gemm_a8w8_blockscale_flydsl(
        q,
        proj.weight,
        scale,
        proj.weight_scale,
        gate_up,
        config,
        isBpreshuffled=True,
    )
    return module.down_proj(module.act_fn(gate_up))


class _Pipeline:
    """One pipeline per communicator, used only by consecutive TP-only layers."""

    def __init__(self, dc, device):
        self.comm = dc.pynccl_comm
        # The caller and RCCL run concurrently. High-priority reductions
        # can delay ready expert slices on gfx950.
        self.reduce = torch.cuda.Stream(device=device)
        self.shared_configs = {}
        self.plans = {}
        self.reverse = {}
        if self.comm is None or self.comm.disabled or self.comm.world_size != 4:
            return
        # Probe the live communicator. These cancellation inputs distinguish
        # the 15 binary reduction trees in BF16 and the same trees in FP32.
        a, b = 134217728.0, 256.0
        signals = (
            (a, -a, 1, 0.25),
            (1, 0.25, a, -a),
            (b, 0.25, -b, 0.25),
            (-b, 1, 0.25, b),
            (a, 1, -a, 0.25),
            (1, a, -a, 0.25),
        )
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
            # Reject a different full-size GEMM implementation. Check all
            # slice boundaries before reusing its accumulation order.
            weight = torch.randn(
                (256, 6144), dtype=x.dtype, device=device, generator=gen
            )
            from aiter.tuned_gemm import tgemm

            expected = tgemm.mm(x, weight, None, otype=torch.float32)
            for part, _, _ in plan:
                actual = _partial_scores(x[part], weight, part.start, rows)
                good.logical_and_((expected[part] == actual).all())
            # Every rank takes the same branch, even on an unsupported topology.
            votes = self.comm.all_reduce(good.float().reshape(1))
            ok = votes.item() == 4
            if ok:
                self.plans[rows] = plan
                self.reverse[rows] = torch.cat(
                    [rev + part.start * 6144 // _slab(rows) for part, _, rev in plan]
                )
            logger.info(
                "IQ2R prefill RCCL rank %d rows %d order check %s",
                self.comm.rank,
                rows,
                ok,
            )

    def checked_plan(self, module, rows, device):
        plan = self.plans.get(rows)
        if plan is None or rows in self.shared_configs:
            return plan

        # Check the entire block-FP8 shared path once per communicator
        # and shape, including the ordinary down projection. All ranks
        # fall back together if their runtime selects an unsupported kernel.
        config = _shared_gate_config(module, rows)
        valid = torch.zeros((), device=device, dtype=torch.bool)
        if config is not None:
            generator = torch.Generator(device=device).manual_seed(
                6331 + self.comm.rank
            )
            x = torch.randn(
                (rows, 6144), device=device, dtype=torch.bfloat16, generator=generator
            )
            reference = module(x)
            valid.copy_(torch.isfinite(reference).all())
            for part, _, _ in plan:
                actual = _shared_slice(module, x[part], config)
                valid.logical_and_((reference[part] == actual).all())
        ok = self.comm.all_reduce(valid.float().reshape(1)).item() == 4
        logger.info(
            "IQ2R prefill shared rank %d rows %d check %s", self.comm.rank, rows, ok
        )
        if not ok:
            del self.plans[rows]
            return None
        self.shared_configs[rows] = config
        return plan

    def run(self, mlp, x, residual, post_weight, eps, plan, validate):
        from atom.model_ops.topK import rocm_aiter_grouped_topk
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        layer = mlp.experts
        method = layer.quant_method
        parent = torch.cuda.current_stream()
        side = mlp.alt_stream
        y, tx, rx, norm, res = (torch.empty_like(x) for _ in range(5))
        valid = pass_scheduled_tokens_gpu(len(x))
        # The parent owns all scratch used by communication and consumes
        # the result after the last reduction. The shared expert retains its
        # own stream and fences the last read before allocator reuse.
        rows = [None if valid is None else torch.empty_like(valid) for _ in plan]
        self.reduce.wait_stream(parent)
        ready = {}
        if validate:
            local = torch.empty_like(x)
            logits_check = torch.empty(
                (len(x), 256), device=x.device, dtype=torch.float32
            )
            shared_check = torch.empty_like(x)
            all_w = torch.empty((len(x), 8), device=x.device, dtype=torch.float32)
            all_ids = torch.empty_like(all_w, dtype=torch.int32)

        def inbound(i):
            part, fwd, _ = plan[i]
            with torch.cuda.stream(self.reduce):
                _reorder(x[part], tx[part], fwd, valid, rows[i], part.start)
                self.comm.all_reduce(tx[part], rx[part])
                ready[i] = self.reduce.record_event()

        # Reuse a slab only after its input reduction and the local MoE have
        # completed. An input-ready event never includes a future output.
        lead = 2 if len(x) == 8192 else 3
        assert len(plan) >= lead
        for i in range(lead):
            inbound(i)
        for i, (part, fwd, rev) in enumerate(plan):
            parent.wait_event(ready[i])
            h = norm[part]
            add_rmsnorm_permuted(
                h, rx[part], residual[part], res[part], post_weight, rev, eps
            )
            side.wait_stream(parent)
            with torch.cuda.stream(side):
                shared = _shared_slice(
                    mlp.shared_experts, h, self.shared_configs[len(x)]
                )
                shared_ready = side.record_event()
            scores = _partial_scores(h, mlp.gate.weight, part.start, len(x))
            scores = layer._routing_logits(h, scores)
            w, ids = rocm_aiter_grouped_topk(
                hidden_states=h,
                gating_output=scores,
                topk=layer.top_k,
                renormalize=layer.renormalize,
                num_expert_group=layer.num_expert_group,
                topk_group=layer.topk_group,
                scoring_func=layer.scoring_func,
                e_score_correction_bias=layer.e_score_correction_bias,
                num_fused_shared_experts=layer.num_fused_shared_experts,
                routed_scaling_factor=layer.routed_scaling_factor,
                num_valid_rows=rows[i],
            )
            w, ids = method.place_experts(layer, w, ids, False)
            method.apply(
                layer=layer,
                x=h,
                topk_weights=w,
                topk_ids=ids,
                activation=layer.activation,
                shared_add=shared,
                shared_ready=shared_ready,
                output=tx[part],
                output_order=rev,
            )
            if validate:
                _reorder(tx[part], local[part], rev)
                logits_check[part].copy_(scores)
                shared_check[part].copy_(shared)
                all_w[part].copy_(w)
                all_ids[part].copy_(ids)
            done = parent.record_event()
            side.wait_event(done)
            with torch.cuda.stream(self.reduce):
                self.reduce.wait_event(done)
                self.comm.all_reduce(tx[part], y[part])
            if i + lead < len(plan):
                inbound(i + lead)
        parent.wait_stream(self.reduce)
        if validate:
            reduced_x = torch.empty_like(x)
            _reorder(rx, reduced_x, self.reverse[len(x)])
            return (
                y,
                res,
                (
                    reduced_x,
                    norm,
                    res,
                    logits_check,
                    all_w,
                    all_ids,
                    shared_check,
                    local,
                ),
            )
        return y, res, None


@lru_cache(maxsize=2)
def _pipeline(dc, device):
    return _Pipeline(dc, device)


def _normal(dc, x, residual, weight, eps, emit):
    result = dc.fused_allreduce_rmsnorm_quant(
        x.contiguous(), residual, weight, eps, emit_bf16=emit
    )
    return result if emit else (*result, x.new_empty((0,)))


def _finish(y, residual, weight, eps, emit, order):
    norm = torch.empty_like(y) if emit else y.new_empty((0,))
    res = torch.empty_like(y)
    q = torch.empty_like(y, dtype=dtypes.fp8)
    scale = torch.empty((len(y), 1), dtype=torch.float32, device=y.device)
    add_rmsnorm_permuted_fp8(q, scale, norm, y, residual, res, weight, order, eps)
    return q, res, scale, norm


class _UnitSum:
    """Use the current communicator's BF16 pre-multiply-sum with exact unit scale."""

    def __init__(self, comm):
        from aiter.dist.device_communicators.pynccl_wrapper import ncclDataTypeEnum

        self.comm = comm
        self.dtype = ncclDataTypeEnum.from_torch(torch.bfloat16)
        op = ct.c_int()
        unit = ct.c_uint16(0x3F80)
        create = comm.nccl.lib.ncclRedOpCreatePreMulSum
        create.argtypes = [
            ct.POINTER(ct.c_int),
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        create.restype = ct.c_int
        comm.nccl.NCCL_CHECK(
            create(ct.byref(op), ct.byref(unit), self.dtype, 1, comm.comm)
        )
        self.op = op.value

    def __call__(self, x, y):
        assert x.is_contiguous() and y.is_contiguous() and x.shape == y.shape
        assert x.dtype == y.dtype == torch.bfloat16
        self.comm.nccl.ncclAllReduce(
            ct.c_void_p(x.data_ptr()),
            ct.c_void_p(y.data_ptr()),
            x.numel(),
            self.dtype,
            self.op,
            self.comm.comm,
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
        )


def _tree_probe(rank, device):
    # For each triple of ranks, the three placements of the small addend
    # identify which pair is reduced first. Two scales separate BF16 and
    # FP32 cancellation. The last words are independent random values.
    rows = []
    for big in (4096.0, 134217728.0):
        for triple in combinations(range(8), 3):
            for i in range(3):
                v = [0.0] * 8
                v[triple[i]] = 1.0
                v[triple[(i + 1) % 3]] = big
                v[triple[(i + 2) % 3]] = -big
                rows.append(v)
    gen = torch.Generator().manual_seed(2127)
    tail = torch.randn((512 - len(rows), 8), generator=gen, device="cpu")
    return (
        torch.cat((torch.tensor(rows, device="cpu"), tail))[:, rank]
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )


def _tree_keys(y):
    # Take just the runs of identical 512-word signatures to the host.
    z = y.view(-1, 512)
    cuts = torch.nonzero((z[1:] != z[:-1]).any(dim=1)).flatten() + 1
    if cuts.numel() > 4096:
        return []
    starts = torch.cat((cuts.new_zeros(1), cuts))
    keys = z.index_select(0, starts).view(torch.uint8).cpu().numpy()
    bounds = starts.tolist() + [len(z)]
    labels = []
    for i, key in enumerate(keys):
        labels.extend([key.tobytes()] * (bounds[i + 1] - bounds[i]))
    return labels


def _column_order(full, first, last, ready):
    # Match each smaller reduction to the full tensor by summation tree.
    # Consume complete 512-word tiles in token order within each stage.
    if not first or not last or len(full) != len(first) + len(last):
        return None
    by_tree = defaultdict(deque)
    for early in (True, False):
        for pos, key in enumerate(full):
            if (pos % 12 < ready) == early:
                by_tree[key].append(pos)
    sources = []
    for key in first + last:
        if not by_tree[key]:
            return None
        src = by_tree[key].popleft()
        if len(sources) < len(first) and src % 12 >= ready:
            return None
        sources.append(src)
    return sources


# Total column groups, groups available at the first transfer and its
# length in 6144-element rows. The communicator is probed before use.
_TP8_COLUMNS = {
    7168: (2, 1, 3584),
    8192: (4, 2, 4022),
    13312: (8, 4, 4992),
    14336: (8, 4, 7168),
    15360: (8, 5, 7680),
    16384: (8, 5, 9532),
}


class _Columns:
    """Outgoing reductions that preserve the live communicator’s summation order."""

    def __init__(self, dc, device):
        self.dc = dc
        self.comm = dc.pynccl_comm
        self.plans = {}
        self.transfer = None
        if self.comm is None or self.comm.disabled:
            return
        if self.comm.world_size == 4:
            self.transfer = self.comm.all_reduce
        elif self.comm.world_size == 8 and hasattr(
            self.comm.nccl.lib, "ncclRedOpCreatePreMulSum"
        ):
            self.transfer = _UnitSum(self.comm)
        else:
            return
        self.stream = torch.cuda.Stream(device=device)

    def _reduce(self, x, out, custom):
        if custom:
            self.dc.ca_comm.all_reduce(x, out=out, use_new=False)
        else:
            self.transfer(x, out)

    def checked(self, rows, device):
        if self.transfer is None:
            return None
        if rows in self.plans:
            return self.plans[rows]
        tp = self.comm.world_size
        if tp == 4:
            # The small-message backend can reduce two 3072-column halves.
            # Above its limit we match the observed full RCCL tree instead.
            chunks, first = (2, 1) if rows <= 5120 else (4, 2)
            split = 2688 if rows == 7168 else rows // 2
        else:
            chunks, first, split = _TP8_COLUMNS[rows]
        parts = (slice(0, split), slice(split, rows))
        signal = _tree_probe(self.comm.rank, device)
        x = signal.repeat(rows * 12).view(rows, 6144)
        ca = self.dc.ca_comm
        custom = ca is not None and ca.should_custom_ar(x)
        supported = custom == (tp == 4 and rows <= 5120) and (
            not custom or ca.should_custom_ar(x[:split])
        )
        vote = x.new_tensor([float(supported)], dtype=torch.float32)
        if self.comm.all_reduce(vote).item() != tp:
            self.plans[rows] = None
            return None

        expected = self.dc.all_reduce(x)
        if custom:
            rev = (
                torch.arange(rows * 12, device=device, dtype=torch.int32)
                .view(2, rows, 6)
                .transpose(0, 1)
                .contiguous()
                .view(-1)
            )
        else:
            partial = torch.empty_like(x)
            for part in parts:
                self.transfer(x[part], partial[part])
            sources = _column_order(
                _tree_keys(expected),
                _tree_keys(partial[:split]),
                _tree_keys(partial[split:]),
                first * 12 // chunks,
            )
            del partial
            rev = (
                None
                if sources is None
                else torch.tensor(sources, device=device, dtype=torch.int32)
                .argsort()
                .int()
            )
        vote = x.new_tensor([float(rev is not None)], dtype=torch.float32)
        plan = None
        if self.comm.all_reduce(vote).item() == tp:
            fwd = rev.argsort()
            gen = torch.Generator(device=device).manual_seed(22812 + self.comm.rank)
            good = torch.ones((), device=device, dtype=torch.bool)
            rx = torch.empty_like(x)
            for rep in range(3):
                if rep:
                    x.normal_(generator=gen)
                    expected = self.dc.all_reduce(x)
                tx = x.view(-1, 512).index_select(0, fwd).view_as(x)
                for part in parts:
                    self._reduce(tx[part], rx[part], custom)
                back = rx.view(-1, 512).index_select(0, rev).view_as(x)
                good.logical_and_(
                    (expected.view(torch.uint8) == back.view(torch.uint8)).all()
                )
            if self.comm.all_reduce(good.float().reshape(1)).item() == tp:
                plan = (chunks, (first, chunks), rev, parts, custom)
        logger.info(
            "IQ2R prefill columns rank %d rows %d order check %s",
            self.comm.rank,
            rows,
            plan is not None,
        )
        self.plans[rows] = plan
        return plan

    def run(
        self, mlp, x, residual, post_weight, post_eps, weight, eps, emit, plan, debug
    ):
        chunks, stops, order, parts, custom = plan
        method = mlp.experts.quant_method
        dc = self.dc
        h, r = dc.fused_allreduce_rmsnorm(
            x.contiguous(), residual, post_weight, post_eps
        )
        parent = torch.cuda.current_stream()
        side = mlp.alt_stream
        side.wait_stream(parent)
        with torch.cuda.stream(side):
            shared = mlp.shared_experts(h)
            shared_ready = side.record_event()
        scores = mlp.gate(h, otype=mlp.router_dtype)
        scores = mlp.experts._routing_logits(h, scores)
        w, ids = method.select_experts(mlp.experts, h, scores)
        w, ids = method.place_experts(mlp.experts, w, ids, False)
        tx, rx = torch.empty_like(x), torch.empty_like(x)
        comm = self.stream

        def transfer(index):
            part = parts[index]
            comm.wait_stream(parent)
            with torch.cuda.stream(comm):
                self._reduce(tx[part], rx[part], custom)

        method.apply(
            layer=mlp.experts,
            x=h,
            topk_weights=w,
            topk_ids=ids,
            activation=mlp.experts.activation,
            shared_add=shared,
            shared_ready=shared_ready,
            output=tx,
            output_order=order,
            column_plan=(chunks, stops, transfer),
        )
        side.wait_stream(parent)
        parent.wait_stream(comm)
        if custom:
            from aiter import get_hip_quant
            from aiter.ops.iq2r import iq2r_glm53_norm_halves_out

            norm, res = torch.empty_like(x), torch.empty_like(x)
            iq2r_glm53_norm_halves_out(norm, res, rx, r, weight, eps)
            q, scale = get_hip_quant(QuantType.per_Token)(norm, quant_dtype=dtypes.fp8)
            result = q, res, scale, norm if emit else x.new_empty((0,))
        else:
            result = _finish(rx, r, weight, eps, emit, order)
        if debug:
            local = tx.view(-1, 512).index_select(0, order).view_as(x)
            output = rx.view(-1, 512).index_select(0, order).view_as(x)
            return (
                dc.all_reduce(x),
                h,
                r,
                scores,
                w,
                ids,
                shared,
                local,
                output,
                *result,
            )
        return result


@lru_cache(maxsize=2)
def _columns(dc, device):
    return _Columns(dc, device)


class _LocalGraphs:
    """Replay one worker's local MoE, with collectives on the caller stream.

    The TP worker executes the layers serially. Each layer consumes the
    previous normalization before the staging buffers are overwritten.
    The graph owns no attention state or request-specific CPU metadata.
    """

    def __init__(self, device, rows):
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream(device=device)
        self.x = torch.empty((rows, 6144), dtype=torch.bfloat16, device=device)
        self.y = torch.empty_like(self.x)
        self.graphs = {}

    def replay(self, h, layer, valid):
        prefix = layer.prefix
        self.x.copy_(h)
        first = prefix not in self.graphs
        if first:

            def compute():
                self.y.copy_(maybe_dual_stream_forward(self.x, prefix))

            parent = torch.cuda.current_stream()
            self.stream.wait_stream(parent)
            with torch.cuda.stream(self.stream):
                compute()
                self.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
                try:
                    compute()
                    if len(h) > 1024 and layer.experts.quant_method.tp_size == 4:
                        self.stream.wait_stream(layer.alt_stream)
                finally:
                    graph.capture_end()
            parent.wait_stream(self.stream)
            self.graphs[prefix] = graph, layer, valid
        graph, owner, counter = self.graphs[prefix]
        if owner is not layer or counter.data_ptr() != valid.data_ptr():
            raise RuntimeError("IQ2R prefill graph bindings changed")
        graph.replay()
        # The caller consumes this immediately in the outgoing collective.
        return self.y, first


@lru_cache(maxsize=7)
def _local_graphs(dc, device, rows):
    return _LocalGraphs(device, rows)


def _graph_input(x, residual, layer):
    from atom.utils.forward_context import (
        get_forward_context,
        pass_scheduled_tokens_gpu,
    )
    from atom.utils.tbo.ubatching import tbo_active

    ctx = get_forward_context()
    batch = ctx.context
    if (
        batch is None
        or batch.is_dummy_run
        or not batch.is_prefill
        or batch.is_draft
        or ctx.in_hipgraph
        or torch.cuda.is_current_stream_capturing()
        or tbo_active()
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.shape != (len(x), 6144)
        or residual.shape != x.shape
        or residual.dtype != x.dtype
        or not residual.is_contiguous()
        or layer.experts.quant_method.tp_size not in (4, 8)
        or layer.router_dtype != torch.float32
    ):
        return None
    return pass_scheduled_tokens_gpu(len(x))


def iq2r_moe_next_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    weight: torch.Tensor,
    eps: float,
    prefix: str,
    emit: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dc = get_tp_group().device_communicator
    layer = get_current_atom_config().compilation_config.static_forward_context[prefix]
    if (
        1024 <= len(x) <= 7168
        and len(x) % 1024 == 0
        and str(len(x)) in envs.ATOM_IQ2R_V5_PREFILL_GRAPHS.split(",")
    ):
        valid = _graph_input(x, residual, layer)
        if valid is not None:
            h, r = dc.fused_allreduce_rmsnorm(x, residual, post_weight, post_eps)
            graph = _local_graphs(dc, x.device, len(x))
            y, first = graph.replay(h, layer, valid)
            out = _normal(dc, y, r, weight, eps, emit)
            if first or envs.ATOM_IQ2R_VALIDATE_OVERLAP:
                ref = _eager(
                    x, residual, post_weight, post_eps, weight, eps, prefix, emit
                )
                if any(
                    a.shape != b.shape
                    or a.dtype != b.dtype
                    or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    for a, b in zip(out, ref, strict=True)
                ):
                    raise RuntimeError(f"IQ2R graph mismatch {prefix} M{len(x)}")
                logger.info(
                    "IQ2R graph exact %s M%d rank %d",
                    prefix,
                    len(x),
                    layer.experts.quant_method.tp_rank,
                )
            return out
    return _eager(x, residual, post_weight, post_eps, weight, eps, prefix, emit)


def _eager(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    weight: torch.Tensor,
    eps: float,
    prefix: str,
    emit: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dc = get_tp_group().device_communicator
    layer = get_current_atom_config().compilation_config.static_forward_context[prefix]
    tp = layer.experts.quant_method.tp_size
    medium = tp == 4 and len(x) in range(2048, 7169, 1024)
    if tp == 8 or medium:
        plan = None
        if (
            (medium or len(x) in _TP8_COLUMNS)
            and not torch.cuda.is_current_stream_capturing()
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
            and layer.router_dtype == torch.float32
        ):
            pipeline = _columns(dc, x.device)
            plan = pipeline.checked(len(x), x.device)
        if plan is not None:
            validate = envs.ATOM_IQ2R_VALIDATE_OVERLAP
            trial = pipeline.run(
                layer,
                x,
                residual,
                post_weight,
                post_eps,
                weight,
                eps,
                emit,
                plan,
                validate,
            )
            if not validate:
                return trial
            h, r = dc.fused_allreduce_rmsnorm(
                x.contiguous(), residual, post_weight, post_eps
            )
            scores = (
                layer.gate(h)
                if layer.router_dtype is None
                else layer.gate(h, otype=layer.router_dtype)
            )
            scores = layer.experts._routing_logits(h, scores)
            method = layer.experts.quant_method
            w, ids = method.select_experts(layer.experts, h, scores)
            w, ids = method.place_experts(layer.experts, w, ids, False)
            shared = layer.shared_experts(h)
            local = maybe_dual_stream_forward(h, prefix)
            reference = _normal(dc, local, r, weight, eps, emit)
            baseline = (
                dc.all_reduce(x),
                h,
                r,
                scores,
                w,
                ids,
                shared,
                local,
                dc.all_reduce(local),
                *reference,
            )
            keys = (
                "incoming",
                "norm",
                "residual",
                "router",
                "weights",
                "ids",
                "shared",
                "local",
                "outgoing",
                "fp8",
                "residual2",
                "scale",
                "mirror",
            )
            diffs = [
                key
                for key, a, b in zip(keys, trial, baseline, strict=True)
                if a.dtype != b.dtype
                or a.shape != b.shape
                or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            ]
            if diffs:
                logger.info("IQ2R overlap mismatch %s M%d %s", prefix, len(x), diffs)
            else:
                logger.info(
                    "IQ2R overlap exact %s M%d rank %d",
                    prefix,
                    len(x),
                    pipeline.comm.rank,
                )
            return reference
        h, res = dc.fused_allreduce_rmsnorm(
            x.contiguous(), residual, post_weight, post_eps
        )
        return _normal(dc, maybe_dual_stream_forward(h, prefix), res, weight, eps, emit)
    if (
        len(x) in _PARTS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
        and layer.router_dtype == torch.float32
        and layer.gate.weight.dtype == torch.bfloat16
        and layer.gate.weight.is_contiguous()
        and layer.gate.weight.shape == (256, 6144)
        and layer.experts.balance_router_logits is None
        and layer.experts.custom_routing_function is None
        and layer.experts.use_grouped_topk
    ):
        pipeline = _pipeline(dc, x.device)
        plan = pipeline.checked_plan(layer.shared_experts, len(x), x.device)
        if plan is not None:
            validate = envs.ATOM_IQ2R_VALIDATE_OVERLAP
            reduced, res, debug = pipeline.run(
                layer, x, residual, post_weight, post_eps, plan, validate
            )
            order = pipeline.reverse[len(x)]
            result = _finish(reduced, res, weight, eps, emit, order)
            if validate:
                # Validation mode always passes the original result forward.
                # Measure no latencies until every layer and rank agrees.
                h, r = dc.fused_allreduce_rmsnorm(
                    x.contiguous(), residual, post_weight, post_eps
                )
                scores = (
                    layer.gate(h)
                    if layer.router_dtype is None
                    else layer.gate(h, otype=layer.router_dtype)
                )
                scores = layer.experts._routing_logits(h, scores)
                method = layer.experts.quant_method
                w, ids = method.select_experts(layer.experts, h, scores)
                w, ids = method.place_experts(layer.experts, w, ids, False)
                shared = layer.shared_experts(h)
                local = maybe_dual_stream_forward(h, prefix)
                reference = _normal(dc, local, r, weight, eps, emit)
                baseline = (
                    dc.all_reduce(x),
                    h,
                    r,
                    scores,
                    w,
                    ids,
                    shared,
                    local,
                    dc.all_reduce(local),
                    *reference,
                )
                normal_y = torch.empty_like(x)
                _reorder(reduced, normal_y, order)
                trial = (*debug, normal_y, *result)
                keys = (
                    "incoming",
                    "norm",
                    "residual",
                    "router",
                    "weights",
                    "ids",
                    "shared",
                    "local",
                    "outgoing",
                    "fp8",
                    "residual2",
                    "scale",
                    "mirror",
                )
                diffs = {}
                for key, a, b in zip(keys, trial, baseline, strict=True):
                    if a.dtype != b.dtype or a.shape != b.shape:
                        diffs[key] = -1
                    elif not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        diffs[key] = int(
                            (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()
                        )
                if diffs:
                    logger.info(
                        "IQ2R overlap mismatch %s M%d %s", prefix, len(x), diffs
                    )
                else:
                    logger.info(
                        "IQ2R overlap exact %s M%d rank %d",
                        prefix,
                        len(x),
                        pipeline.comm.rank,
                    )
                return reference
            return result
    h, res = dc.fused_allreduce_rmsnorm(x.contiguous(), residual, post_weight, post_eps)
    return _normal(dc, maybe_dual_stream_forward(h, prefix), res, weight, eps, emit)


def _fake(x, residual, post_weight, post_eps, weight, eps, prefix, emit):
    return (
        torch.empty_like(x, dtype=dtypes.fp8),
        torch.empty_like(residual),
        x.new_empty((x.shape[0], 1), dtype=torch.float32),
        torch.empty_like(x) if emit else x.new_empty((0,)),
    )


direct_register_custom_op(
    op_name="iq2r_moe_next_norm",
    op_func=iq2r_moe_next_norm,
    mutates_args=(),
    fake_impl=_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
