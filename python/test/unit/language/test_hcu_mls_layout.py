# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Native-width reads from version-1 HCU byte MLS layouts."""

import pytest
import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.hcu import (
    MlsSharedLayout,
    MmacLayout,
    matrix_load,
)


def require_gfx938():
    if (not torch.cuda.is_available() or triton.runtime.driver.active.get_current_target().arch != "gfx938"):
        pytest.skip("requires gfx938 version-1 MLS encodings")


@g.jit
def mls_byte_matrix_load_kernel(X, Y, M: gl.constexpr, BM: gl.constexpr, HEADS: gl.constexpr, TILE_M: gl.constexpr):
    sh: gl.constexpr = MlsSharedLayout(0, (TILE_M, 2048 // TILE_M), bits=8, version=1)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=3, instr_shape=[16, 16, 32], mmac_layout=MmacLayout.LIT,
                                             warps_per_cta=[1, 4], tiles_per_warp=[BM // 16, 4])
    op: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    store: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [4, 1], [1, 0])
    buf = gl.allocate_shared_memory(X.dtype.element_ty, (BM, HEADS * 128), sh)
    row = gl.program_id(0) * BM
    head = gl.program_id(0) + 1
    if HEADS == 1:
        matrix_load(buf, X + head * 128, (M, 128), (1024, 1), (row, 0), warps=(4, 1))
    else:
        matrix_load(buf, X, (M, 1024), (1024, 1), (row, head * 128), warps=(2, 2), boundary_check=(0, ) if M % BM else
                    ())
    gl.inline_asm_elementwise("s_waitcnt 0\n\ts_mov_b32 $0, 0", "=s,~{memory}", [], dtype=gl.int32, is_pure=False,
                              pack=1)
    gl.thread_barrier()
    rows = gl.arange(0, BM, layout=gl.SliceLayout(1, store))
    dims = gl.arange(0, 128, layout=gl.SliceLayout(0, store))
    for h in gl.static_range(HEADS):
        view = buf if HEADS == 1 else buf.slice(h * 128, 128, 1)
        # Keep the operand layout observable before converting to a store layout.
        values = gl.inline_asm_elementwise("v_mov_b32 $0, $1;", "=v,v", [view.load(op)], dtype=X.dtype.element_ty,
                                           is_pure=True, pack=4)
        gl.store(Y + (row + rows[:, None]) * (HEADS * 128) + h * 128 + dims[None, :], gl.convert_layout(values, store),
                 row + rows[:, None] < M)


@pytest.mark.parametrize("bm,heads,tail,tile_m", [
    (16, 1, 0, 16),
    (32, 1, 0, 16),
    (32, 4, 0, 16),
    (64, 4, 0, 16),
    (32, 4, 15, 16),
    (64, 4, 15, 16),
    (32, 2, 0, 32),
    (64, 2, 0, 32),
    (64, 2, 15, 32),
])
def test_mls_byte_matrix_load(bm, heads, tail, tile_m):
    require_gfx938()
    gen = torch.Generator(device="cuda").manual_seed(103)
    m = 2 * bm - tail
    x = torch.randint(256, (2 * bm, 8, 128), generator=gen, dtype=torch.uint8, device="cuda")
    out = torch.empty((m, heads, 128), dtype=torch.uint8, device=x.device)
    compiled = mls_byte_matrix_load_kernel[(2, )](x.view(torch.float8_e4m3fn), out.view(torch.float8_e4m3fn), m, bm,
                                                  heads, tile_m, num_warps=4)
    ref = torch.cat((x[:bm, 1:1 + heads], x[bm:m, 2:2 + heads]))
    assert torch.equal(out, ref)
    assert "ds_read_matrix_trans_format" in compiled.asm["amdgcn"]
    load_insn = "matrix_load_64x32_b8" if tile_m == 32 else "matrix_load_128x16_b8"
    assert load_insn in compiled.asm["amdgcn"]
