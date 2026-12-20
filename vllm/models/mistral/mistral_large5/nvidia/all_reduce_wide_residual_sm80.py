# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-kernel TP=2 all-reduce + wide-residual write + read + RMSNorm for sm80.

Each row's program pushes its rank's partial sublayer output into the peer's
staging buffer over NVLink, waits for the peer's partial to land in its own
staging buffer, and then runs the same write + read + RMSNorm as
`_fused_wide_read_rms_norm_tiled3_kernel`. The two partials are summed in fp32
and rounded to bf16 before use, which is exactly what the custom all-reduce
(`cross_device_reduce_1stage<bf16, 2>`) produces, so the outputs are bitwise
identical to all-reduce followed by the Triton kernel.

The staging rows use a low-latency (LL) layout in the style of NCCL's LL
protocol: each 64-bit word carries element k of each of the row's three
1024-wide tiles plus a 16-bit flag, written by a single aligned 8-byte store,
and the reader polls until every word's flag carries the current call number.
A separate flag would need a system-scope release fence per program after the
data stores, which costs more than the extra third of NVLink traffic at decode
sizes.

Staging buffers live in IPC-shared memory opened once at startup, so the
kernel takes only fixed pointers and replays under CUDA graphs without buffer
registration. Rows are double-buffered by call parity: a rank can be at most
one call ahead of its peer for a given row (it cannot finish call k+1 before
the peer has sent k+1, which the peer does only after finishing call k), so a
slot is never overwritten while the peer still reads it. Per-row call counters
live in device memory and advance inside the kernel, which keeps graph replays
and eager calls in step on both ranks.

Both ranks must launch the same sequence of calls with the same row counts:
a call one rank skips (or sends down another path) leaves its peer spinning.
Program i waits only on the peer's program i, and both GPUs dispatch programs
in index order, so a grid larger than one wave still makes progress.
"""

import torch
import torch.distributed as dist
from vllm.triton_utils import tl, tldevice, triton

_TILE = 1024
_HIDDEN = 3 * _TILE
# Same warp count as the tiled3 kernel: the RMSNorm sum's reduction tree, and
# so its rounding, depends on it.
_NUM_WARPS = 8


@triton.jit
def _ll_pack(x0: tl.tensor, x1: tl.tensor, x2: tl.tensor, flag: tl.tensor) -> tl.tensor:
    return (
        x0.to(tl.uint16, bitcast=True).to(tl.uint64)
        | (x1.to(tl.uint16, bitcast=True).to(tl.uint64) << 16)
        | (x2.to(tl.uint16, bitcast=True).to(tl.uint64) << 32)
        | (flag << 48)
    ).to(tl.int64, bitcast=True)


@triton.jit
def _ll_lane(word: tl.tensor, shift: tl.constexpr) -> tl.tensor:
    lane = (word.to(tl.uint64, bitcast=True) >> shift) & 0xFFFF
    return lane.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _ll_missing(word: tl.tensor, flag: tl.tensor) -> tl.tensor:
    seen = word.to(tl.uint64, bitcast=True) >> 48
    return tl.sum((seen != flag).to(tl.int32), axis=0)


@triton.jit
def _ar2_wide_read_rms_norm_tiled3_kernel(
    partial_ptr: tl.tensor,
    peer_stage_addr: tl.tensor,
    local_stage_addr: tl.tensor,
    counter_ptr: tl.tensor,
    streams_ptr: tl.tensor,
    read_logit_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    out_ptr: tl.tensor,
    read_logit2_ptr: tl.tensor,
    weight2_ptr: tl.tensor,
    out2_ptr: tl.tensor,
    extra_update_ptr: tl.tensor,
    write_logit_ptr: tl.tensor,
    retention_logit_ptr: tl.tensor,
    new_streams_ptr: tl.tensor,
    streams_row_stride: tl.tensor,
    out_row_stride: tl.tensor,
    out2_row_stride: tl.tensor,
    partial_row_stride: tl.tensor,
    extra_update_row_stride: tl.tensor,
    eps: tl.tensor,
    eps2: tl.tensor,
    max_forget: tl.tensor,
    NUM_STREAMS: tl.constexpr,
    TILE: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, TILE)
    c1 = c0 + TILE
    c2 = c0 + 2 * TILE
    H: tl.constexpr = 3 * TILE

    call = tl.load(counter_ptr + row) + 1
    flag = (call & 0xFFFF).to(tl.uint64)
    # One LL row is TILE 64-bit words.
    stage_off = (((call & 1).to(tl.int64)) * MAX_ROWS + row) * TILE

    p_row = partial_ptr + row * partial_row_stride
    p0 = tl.load(p_row + c0)
    p1 = tl.load(p_row + c1)
    p2 = tl.load(p_row + c2)
    row_ptr = streams_ptr + row * streams_row_stride
    new_row_ptr = new_streams_ptr + row * (H * NUM_STREAMS)
    if EXTRA_UPDATE:
        eu_row = extra_update_ptr + row * extra_update_row_stride
        e0 = tl.load(eu_row + c0).to(tl.float32)
        e1 = tl.load(eu_row + c1).to(tl.float32)
        e2 = tl.load(eu_row + c2).to(tl.float32)

    # Issue every local load before the NVLink store: a load after a store to
    # a possibly aliasing address cannot be hoisted above it.
    sp = row_ptr
    a0 = tl.load(sp + c0)
    a1 = tl.load(sp + c1)
    a2 = tl.load(sp + c2)
    sp = row_ptr + H
    b0 = tl.load(sp + c0)
    b1 = tl.load(sp + c1)
    b2 = tl.load(sp + c2)
    sp = row_ptr + 2 * H
    d0 = tl.load(sp + c0)
    d1 = tl.load(sp + c1)
    d2 = tl.load(sp + c2)

    peer_stage = tl.multiple_of(
        peer_stage_addr.to(tl.pointer_type(tl.int64)) + stage_off, 16
    )
    tl.store(peer_stage + c0, _ll_pack(p0, p1, p2, flag))

    local_stage = tl.multiple_of(
        local_stage_addr.to(tl.pointer_type(tl.int64)) + stage_off, 16
    )
    word = tl.load(local_stage + c0, volatile=True)
    while _ll_missing(word, flag) != 0:
        word = tl.load(local_stage + c0, volatile=True)
    # Every warp has read the counter once the CTA-wide poll has completed.
    tl.debug_barrier()
    tl.store(counter_ptr + row, call)
    q0 = _ll_lane(word, 0)
    q1 = _ll_lane(word, 16)
    q2 = _ll_lane(word, 32)
    # The all-reduce result: fp32 sum of the two partials rounded to bf16.
    u0 = (p0.to(tl.float32) + q0.to(tl.float32)).to(p0.dtype).to(tl.float32)
    u1 = (p1.to(tl.float32) + q1.to(tl.float32)).to(p1.dtype).to(tl.float32)
    u2 = (p2.to(tl.float32) + q2.to(tl.float32)).to(p2.dtype).to(tl.float32)
    if EXTRA_UPDATE:
        u0 += e0
        u1 += e1
        u2 += e2

    m0 = tl.zeros([TILE], dtype=tl.float32)
    m1 = tl.zeros([TILE], dtype=tl.float32)
    m2 = tl.zeros([TILE], dtype=tl.float32)
    n0 = tl.zeros([TILE], dtype=tl.float32)
    n1 = tl.zeros([TILE], dtype=tl.float32)
    n2 = tl.zeros([TILE], dtype=tl.float32)
    for s in tl.static_range(3):
        if s == 0:
            x0, x1, x2 = a0, a1, a2
        elif s == 1:
            x0, x1, x2 = b0, b1, b2
        else:
            x0, x1, x2 = d0, d1, d2
        write = tl.sigmoid(tl.load(write_logit_ptr + s)) * 2.0
        ret = tl.fma(tl.sigmoid(-tl.load(retention_logit_ptr + s)), -max_forget, 1.0)
        x0 = tl.fma(u0, write, x0.to(tl.float32) * ret).to(x0.dtype)
        x1 = tl.fma(u1, write, x1.to(tl.float32) * ret).to(x1.dtype)
        x2 = tl.fma(u2, write, x2.to(tl.float32) * ret).to(x2.dtype)
        np = new_row_ptr + s * H
        tl.store(np + c0, x0)
        tl.store(np + c1, x1)
        tl.store(np + c2, x2)
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        factor = (
            tldevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit))
            .to(x0.dtype)
            .to(tl.float32)
        )
        m0 = tl.fma(factor, x0.to(tl.float32), m0)
        m1 = tl.fma(factor, x1.to(tl.float32), m1)
        m2 = tl.fma(factor, x2.to(tl.float32), m2)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = (
                tldevice.div_rn(
                    tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit2)
                )
                .to(x0.dtype)
                .to(tl.float32)
            )
            n0 = tl.fma(factor2, x0.to(tl.float32), n0)
            n1 = tl.fma(factor2, x1.to(tl.float32), n1)
            n2 = tl.fma(factor2, x2.to(tl.float32), n2)

    if STORE_NORMED:
        w0 = tl.load(weight_ptr + c0)
        w1 = tl.load(weight_ptr + c1)
        w2 = tl.load(weight_ptr + c2)
        m0 = m0.to(w0.dtype).to(tl.float32)
        m1 = m1.to(w1.dtype).to(tl.float32)
        m2 = m2.to(w2.dtype).to(tl.float32)
        var = tldevice.div_rn(
            tl.sum(m0 * m0 + m1 * m1 + m2 * m2, axis=0), tl.full([], H, tl.float32)
        )
        rstd = tldevice.rsqrt(var + eps)
        op = out_ptr + row * out_row_stride
        tl.store(op + c0, (m0 * rstd * w0.to(tl.float32)).to(w0.dtype))
        tl.store(op + c1, (m1 * rstd * w1.to(tl.float32)).to(w1.dtype))
        tl.store(op + c2, (m2 * rstd * w2.to(tl.float32)).to(w2.dtype))
    if READ2 and STORE_NORMED2:
        w0 = tl.load(weight2_ptr + c0)
        w1 = tl.load(weight2_ptr + c1)
        w2 = tl.load(weight2_ptr + c2)
        n0 = n0.to(w0.dtype).to(tl.float32)
        n1 = n1.to(w1.dtype).to(tl.float32)
        n2 = n2.to(w2.dtype).to(tl.float32)
        var2 = tldevice.div_rn(
            tl.sum(n0 * n0 + n1 * n1 + n2 * n2, axis=0), tl.full([], H, tl.float32)
        )
        rstd2 = tldevice.rsqrt(var2 + eps2)
        op2 = out2_ptr + row * out2_row_stride
        tl.store(op2 + c0, (n0 * rstd2 * w0.to(tl.float32)).to(w0.dtype))
        tl.store(op2 + c1, (n1 * rstd2 * w1.to(tl.float32)).to(w1.dtype))
        tl.store(op2 + c2, (n2 * rstd2 * w2.to(tl.float32)).to(w2.dtype))


class Sm80AllReduceWideResidual:
    """IPC staging buffers and per-row call counters for one TP=2 group."""

    def __init__(
        self,
        *,
        rank: int,
        cpu_group: dist.ProcessGroup,
        max_rows: int,
        num_streams: int,
        device: torch.device,
    ) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        assert rank in (0, 1), rank
        assert num_streams == 3, num_streams
        self.rank = rank
        self.max_rows = max_rows
        self.num_streams = num_streams
        self.hidden_size = _HIDDEN
        # Two parity slots of max_rows LL rows (_TILE 64-bit words each).
        stage_bytes = 2 * max_rows * _TILE * 8
        with torch.accelerator.device_index(device.index):
            self._ptrs = CustomAllreduce.create_shared_buffer(
                stage_bytes, group=cpu_group
            )
            self.counter = torch.zeros(max_rows, dtype=torch.int32, device=device)
            torch.accelerator.synchronize()
        # Both ranks' zeroed buffers must exist before either writes to its peer.
        dist.barrier(group=cpu_group)
        self.local_stage = self._ptrs[rank]
        self.peer_stage = self._ptrs[1 - rank]

    def eligible(self, num_tokens: int) -> bool:
        return 0 < num_tokens <= self.max_rows

    def run_into(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        store_normed: bool,
        read_logit2: torch.Tensor | None,
        weight2: torch.Tensor | None,
        eps2: float,
        store_normed2: bool,
        new_streams: torch.Tensor,
        out: torch.Tensor,
        out2: torch.Tensor,
    ) -> None:
        num_tokens = streams.shape[0]
        read2 = read_logit2 is not None
        _ar2_wide_read_rms_norm_tiled3_kernel[(num_tokens,)](
            partial,
            self.peer_stage,
            self.local_stage,
            self.counter,
            streams,
            read_logit,
            weight,
            out if store_normed else streams,
            read_logit2 if read2 else read_logit,
            weight2 if read2 else weight,
            out2 if (read2 and store_normed2) else streams,
            partial if extra_update is None else extra_update,
            write_logit,
            retention_logit,
            new_streams,
            streams.stride(0),
            out.stride(0) if store_normed else 0,
            out2.stride(0) if (read2 and store_normed2) else 0,
            partial.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            eps,
            eps2,
            max_forget,
            NUM_STREAMS=self.num_streams,
            TILE=_TILE,
            MAX_ROWS=self.max_rows,
            STORE_NORMED=store_normed,
            READ2=read2,
            STORE_NORMED2=read2 and store_normed2,
            EXTRA_UPDATE=extra_update is not None,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
