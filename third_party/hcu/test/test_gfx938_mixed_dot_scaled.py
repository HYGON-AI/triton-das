# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _mixed_dot_scaled(Q, FP4, Scale, Out, FP4_ON_LHS: tl.constexpr):
    r = tl.arange(0, 32)
    k = tl.arange(0, 128)
    kb = tl.arange(0, 64)
    g = tl.arange(0, 4)
    q = tl.load(Q + r[:, None] * 128 + k[None, :])
    fp4 = tl.load(FP4 + r[:, None] * 64 + kb[None, :])
    scale = tl.load(Scale + r[:, None] * 4 + g[None, :])
    if FP4_ON_LHS:
        score = tl.dot_scaled(fp4, scale, "e2m1", tl.trans(q), None, "bf16")
    else:
        score = tl.dot_scaled(q, None, "bf16", tl.trans(fp4), scale, "e2m1")
    tl.store(Out + r[:, None] * 32 + r[None, :], score)


@pytest.mark.parametrize("fp4_on_lhs", [False, True], ids=["fp4-rhs", "fp4-lhs"])
@pytest.mark.parametrize("unit_scale", [True, False], ids=["unit-scale", "varying-scale"])
def test_hcu_bf16_fp4_dot_scaled(fp4_on_lhs, unit_scale):
    if not torch.cuda.is_available():
        pytest.skip("requires gfx938 or gfx946")
    target = triton.runtime.driver.active.get_current_target()
    if target is None or target.backend != "hip" or target.arch not in ("gfx938", "gfx946"):
        pytest.skip("requires gfx938 or gfx946")

    rows = torch.arange(32)[:, None]
    k = torch.arange(128)[None, :]
    if unit_scale:
        # Exercise all 16 FP4 codes, including a dot with 128 products of 1.0.
        codes = (rows % 16).expand(32, 128)
        q = torch.ones((32, 128), dtype=torch.bfloat16)
        scale = torch.full((32, 4), 127, dtype=torch.uint8)
    else:
        # Vary the high/low nibbles as well as scale bytes across rows and K32 groups.
        codes = (rows + k) % 16
        q = ((rows * 3 + k * 5) % 11 - 5).to(torch.bfloat16)
        scale = (125 + (rows + torch.arange(4)[None, :]) % 4).to(torch.uint8)

    fp4 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[codes & 7]
    values = torch.where(codes < 8, values, -values)
    values *= (2.0 ** (scale.float() - 127)).repeat_interleave(32, dim=1)
    expected = values @ q.float().T if fp4_on_lhs else q.float() @ values.T

    out = torch.empty((32, 32), device="cuda", dtype=torch.float32)
    kernel = _mixed_dot_scaled[(1,)](q.cuda(), fp4.cuda(), scale.cuda(), out, fp4_on_lhs, matrix_instr_nonkdim=16)
    if target.arch == "gfx946":
        assert "v_cvt_scale_pk_bf16_fp4" in kernel.asm["amdgcn"]
        assert "v_cvt_scalef32_pk_bf16_fp4" not in kernel.asm["amdgcn"]
        assert "v_mmac_f32_16x16x16_bf16" in kernel.asm["amdgcn"]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fp4_on_lhs", [False, True], ids=["fp4-rhs", "fp4-lhs"])
@pytest.mark.parametrize("scale_byte", [0, 1, 255])
def test_gfx938_bf16_fp4_dot_scaled_e8m0_edges(fp4_on_lhs, scale_byte):
    if not torch.cuda.is_available():
        pytest.skip("requires gfx938")
    target = triton.runtime.driver.active.get_current_target()
    if target is None or target.backend != "hip" or target.arch != "gfx938":
        pytest.skip("requires gfx938")

    # Positive FP4 0.5 in both nibbles. With 255, no product can introduce
    # NaN via 0 * infinity: NaN must come from the E8M0 scale itself.
    fp4 = torch.full((32, 64), 0x11, dtype=torch.uint8, device="cuda")
    scale = torch.full((32, 4), scale_byte, dtype=torch.uint8, device="cuda")
    # Amplify subnormal BF16 values in the dot so the FP32 result is normal.
    q = torch.full((32, 128), 2.0**32, dtype=torch.bfloat16, device="cuda")
    out = torch.empty((32, 32), dtype=torch.float32, device="cuda")
    _mixed_dot_scaled[(1,)](q, fp4, scale, out, fp4_on_lhs, matrix_instr_nonkdim=16)

    expected = float("nan") if scale_byte == 255 else 2.0**(scale_byte - 89)
    torch.testing.assert_close(out.cpu(), torch.full((32, 32), expected), rtol=0, atol=0, equal_nan=True)
