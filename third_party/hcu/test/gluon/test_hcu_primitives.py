# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Compile-time and runtime tests for HCU raw LDS and low-level Gluon primitives."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.amd.hcu import (
    allocate_raw_shared_memory,
    ds_bpermute,
    ds_read_matrix,
    wait_vmcnt,
)


def _require_gfx946():
    if not torch.cuda.is_available():
        pytest.skip("requires an HCU device")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx946":
        pytest.skip("requires gfx946")


@g.jit
def _raw_lds_kernel(out_ptr, NBYTES: gl.constexpr, ALIGN: gl.constexpr):
    smem = allocate_raw_shared_memory(NBYTES, alignment=ALIGN)
    data = ds_read_matrix(smem, dtype=gl.bfloat16)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    gl.store(out_ptr + gl.arange(0, 2048, layout=layout), data.to(gl.int16, bitcast=True).to(gl.int32))


@g.jit
def _raw_lds_reuse_kernel(out_ptr):
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [1], [0])
    buf0 = allocate_raw_shared_memory(126976, alignment=128)
    d0 = ds_read_matrix(buf0, dtype=gl.bfloat16, layout=layout)
    buf1 = allocate_raw_shared_memory(4096, alignment=128)
    d1 = ds_read_matrix(buf1, dtype=gl.bfloat16, layout=layout)
    offs = gl.arange(0, 512, layout=layout)
    gl.store(out_ptr + offs, d0.to(gl.int16, bitcast=True).to(gl.int32))
    gl.store(out_ptr + 512 + offs, d1.to(gl.int16, bitcast=True).to(gl.int32))


@g.jit
def _wait_and_read_kernel(out_ptr, offset_ptr):
    dyn_off = gl.load(offset_ptr).to(gl.int32)
    wait_vmcnt(0)
    buf = allocate_raw_shared_memory(4096, alignment=128)
    plain_x: gl.constexpr = gl.BlockedLayout([8], [64], [1], [0])
    plain_y: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
    x = ds_read_matrix(buf, byte_offset=256, tile=(32, 16), dtype=gl.bfloat16)
    y = ds_read_matrix(buf, byte_offset=dyn_off, tile=(16, 16), transpose=True,
                       dtype=gl.int32, layout=plain_y, shape=[256])
    offs_x = gl.arange(0, 512, layout=plain_x)
    offs_y = gl.arange(0, 256, layout=plain_y)
    gl.store(out_ptr + offs_x, x.to(gl.int16, bitcast=True).to(gl.int32))
    gl.store(out_ptr + 512 + offs_y, y)


@g.jit
def _bpermute_reverse_kernel(x_ptr, y_ptr):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    lanes = gl.arange(0, 64, layout=layout)
    vals = gl.load(x_ptr + lanes)
    rev_lanes = 63 - lanes
    out = ds_bpermute(rev_lanes, vals)
    gl.store(y_ptr + lanes, out)


@g.jit
def _raw_lds_no_alias_kernel(out_ptr, scratch_in_ptr, scratch_out_ptr):
    raw = allocate_raw_shared_memory(126976, alignment=1024)
    writer: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    tile = raw._reinterpret(gl.float16, [512], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    tile.store(gl.arange(0, 512, layout=writer).to(gl.float16))

    # Keep raw live across convert_layout scratch allocation.
    la: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [4, 1], [1, 0])
    lb: gl.constexpr = gl.BlockedLayout([2, 1], [16, 4], [1, 4], [0, 1])
    r = gl.arange(0, 32, layout=gl.SliceLayout(1, la))
    c = gl.arange(0, 32, layout=gl.SliceLayout(0, la))
    x = gl.load(scratch_in_ptr + r[:, None] * 32 + c[None, :])
    y = gl.convert_layout(x, lb)
    r2 = gl.arange(0, 32, layout=gl.SliceLayout(1, lb))
    c2 = gl.arange(0, 32, layout=gl.SliceLayout(0, lb))
    gl.store(scratch_out_ptr + r2[:, None] * 32 + c2[None, :], y)

    reader: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    data = ds_read_matrix(raw, tile=(32, 16), dtype=gl.float16, layout=reader)
    gl.store(out_ptr + gl.arange(0, 2048, layout=reader), data.to(gl.int16, bitcast=True).to(gl.int32))


@g.jit
def _ds_read_dynamic_offset_kernel(out_ptr, stage):
    writer: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    reader: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    buf = allocate_raw_shared_memory(2048, alignment=1024)
    vals = gl.where(gl.arange(0, 1024, layout=writer) < 512, 3., 7.).to(gl.float16)
    buf._reinterpret(gl.float16, [1024], layout).store(vals)
    data = ds_read_matrix(buf, byte_offset=stage * 1024, tile=(32, 16), dtype=gl.float16, layout=reader)
    gl.store(out_ptr + gl.arange(0, 2048, layout=reader), data)


@g.jit
def _invalid_ds_read_kernel(out_ptr, TILE: gl.constexpr, INTERLEAVE: gl.constexpr, DTYPE: gl.constexpr):
    buf = allocate_raw_shared_memory(1024, alignment=128)
    data = ds_read_matrix(buf, tile=TILE, interleave=INTERLEAVE, dtype=DTYPE)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [1], [0])
    gl.store(out_ptr + gl.arange(0, 512, layout=layout), data.to(gl.int32))


def test_raw_shared_exact_bytes_compile():
    source = GluonASTSource(
        _raw_lds_kernel,
        signature={"out_ptr": "*i32"},
        constexprs={"NBYTES": 126976, "ALIGN": 128},
        attrs={(0,): [["tt.divisibility", 16]]},
    )
    kernel = triton.compile(source, target=GPUTarget("hip", "gfx946", 64), options={"num_warps": 4})
    assert kernel.metadata.shared == 126976
    assert "ds_read_matrix_format" in kernel.asm["amdgcn"]


def test_raw_lds_reuse_compile():
    source = GluonASTSource(
        _raw_lds_reuse_kernel,
        signature={"out_ptr": "*i32"},
        constexprs={},
        attrs={(0,): [["tt.divisibility", 16]]},
    )
    kernel = triton.compile(source, target=GPUTarget("hip", "gfx946", 64), options={"num_warps": 1})
    assert kernel.metadata.shared == 126976

    concurrent = GluonASTSource(
        _raw_lds_no_alias_kernel,
        signature={"out_ptr": "*i32", "scratch_in_ptr": "*fp32", "scratch_out_ptr": "*fp32"},
        constexprs={},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    concurrent_kernel = triton.compile(concurrent, target=GPUTarget("hip", "gfx946", 64), options={"num_warps": 4})
    assert concurrent_kernel.metadata.shared > 126976
    assert "ds_read_matrix_format" in concurrent_kernel.asm["amdgcn"]


def test_wait_vmcnt_and_ds_read_matrix_compile():
    source = GluonASTSource(
        _wait_and_read_kernel,
        signature={"out_ptr": "*i32", "offset_ptr": "*i32"},
        constexprs={},
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    kernel = triton.compile(source, target=GPUTarget("hip", "gfx946", 64), options={"num_warps": 1})
    asm = kernel.asm["amdgcn"]
    assert "s_waitcnt vmcnt(0)" in asm
    assert "ds_read_matrix_format" in asm
    assert "ds_read_matrix_trans_format" in asm


@pytest.mark.parametrize("tile,interleave,dtype,msg", [
    ((24, 16), 1, gl.bfloat16, "tile dimensions must be in"),
    ((32, 16), 3, gl.bfloat16, "interleave must be in"),
    ((32, 16), 1, gl.float64, "unsupported dtype for ds_read_matrix"),
])
def test_ds_read_matrix_semantic_validation(tile, interleave, dtype, msg):
    source = GluonASTSource(
        _invalid_ds_read_kernel,
        signature={"out_ptr": "*i32"},
        constexprs={"TILE": tile, "INTERLEAVE": interleave, "DTYPE": dtype},
        attrs={(0,): [["tt.divisibility", 16]]},
    )
    with pytest.raises(Exception, match=msg):
        triton.compile(source, target=GPUTarget("hip", "gfx946", 64), options={"num_warps": 1})


def test_ds_bpermute_compile():
    source = GluonASTSource(
        _bpermute_reverse_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={},
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    kernel = triton.compile(source, target=GPUTarget("hip", "gfx946", 64), options={"num_warps": 1})
    assert "ds_bpermute_b32" in kernel.asm["amdgcn"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_ds_bpermute_reverse_runtime(dtype):
    _require_gfx946()
    x = torch.arange(64, device="cuda", dtype=dtype)
    y = torch.empty_like(x)
    _bpermute_reverse_kernel[(1,)](x, y, num_warps=1)
    torch.testing.assert_close(y.cpu(), torch.arange(63, -1, -1, dtype=dtype), rtol=0, atol=0)


def test_raw_lds_non_aliasing_runtime():
    _require_gfx946()
    out = torch.full((2048,), -1, device="cuda", dtype=torch.int32)
    x = torch.randn((32, 32), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    kernel = _raw_lds_no_alias_kernel[(1,)](out, x, y, num_warps=4)
    assert kernel.metadata.shared > 126976
    bits = out.cpu().reshape(4, 512).sort(dim=1).values
    expected = torch.arange(512, dtype=torch.float16).view(torch.int16).int()
    torch.testing.assert_close(bits, expected.expand(4, -1), rtol=0, atol=0)
    torch.testing.assert_close(y.cpu(), x.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("stage,expected", [(0, 3.0), (1, 7.0)])
def test_ds_read_matrix_dynamic_offset_runtime(stage, expected):
    _require_gfx946()
    out = torch.empty(2048, device="cuda", dtype=torch.float16)
    _ds_read_dynamic_offset_kernel[(1,)](out, stage, num_warps=4)
    torch.testing.assert_close(out, torch.full_like(out, expected), rtol=0, atol=0)
