import pytest
import torch

import triton
import triton.language as tl
from triton.language.extra import libdevice


def is_hcu():
    if not torch.cuda.is_available():
        return False
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "hip" and target.arch in ("gfx928", "gfx936", "gfx938", "gfx946", "gfx92a")


pytestmark = pytest.mark.skipif(not is_hcu(), reason="requires an HCU GPU")


@triton.jit
def math_kernel(X, Y, N: tl.constexpr, OP: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, other=1).to(tl.float32)
    if OP == "sqrt":
        y = tl.sqrt(x)
    elif OP == "exp2":
        y = tl.exp2(x)
    elif OP == "log2":
        y = tl.log2(x)
    elif OP == "log":
        y = tl.log(x)
    elif OP == "rsqrt":
        y = tl.rsqrt(x)
    elif OP == "libdevice_rsqrt":
        y = libdevice.rsqrt(x)
    tl.store(Y + i, y, i < N)


@pytest.mark.parametrize("flush_denorm", [None, False, True])
@pytest.mark.parametrize("op", ["sqrt", "rsqrt", "exp2", "log2", "log"])
def test_math_ftz_option(op, flush_denorm):
    # Omitted options retain legacy lowering; explicit False selects non-FTZ.
    host = (torch.tensor([-1., 0., 1.]) if op == "exp2" else
            torch.tensor([1, 2, 0x007fffff, 0x3f800000], dtype=torch.int32).view(torch.float32))
    x = host.cuda()
    out = torch.empty_like(x)
    options = {} if flush_denorm is None else {"allow_flush_denorm": flush_denorm}
    kernel = math_kernel[(1,)](x, out, x.numel(), op, 256, **options)
    assert kernel.metadata.allow_flush_denorm_explicitly_set is (flush_denorm is not None)
    intrinsic = {"sqrt": "sqrt", "rsqrt": "rsq", "exp2": "exp2", "log2": "log", "log": "log"}[op]
    if flush_denorm is not False or op in ("sqrt", "log2", "log"):
        assert "llvm.amdgcn." + intrinsic + ".f32" in kernel.asm["llir"]
    if op in ("log2", "log"):
        assert "__ocml_log" not in kernel.asm["llir"]
    if flush_denorm is False and op in ("sqrt", "rsqrt", "log2", "log"):
        # Importing flash_attn during collection can enable CPU FTZ/DAZ.
        # Build the reference directly in FP64: converting the FP32 host
        # tensor to FP64 under DAZ would turn its subnormal inputs into zero.
        ref_input = torch.tensor([2.0**-149, 2.0**-148, 2.0**-126 - 2.0**-149, 1.0], dtype=torch.float64)
        if op == "log2":
            ref = ref_input.log2()
            rtol = 2e-7
        elif op == "log":
            ref = ref_input.log()
            rtol = 3e-7
        else:
            ref = ref_input.sqrt()
            if op == "rsqrt":
                ref = ref.reciprocal()
            rtol = 1.2e-7
        torch.testing.assert_close(out.cpu(), ref.float(), rtol=rtol, atol=0)
        return
    if op == "exp2":
        if flush_denorm is False:
            assert "llvm.exp2.f32" in kernel.asm["llir"]
        expected = torch.tensor([0.5, 1., 2.])
    elif op in ("log2", "log"):
        expected = torch.tensor([float("-inf"), float("-inf"), float("-inf"), 0.0])
    elif op == "sqrt":
        expected = torch.tensor([0., 0., 0., 1.])
    else:
        expected = torch.tensor([float("inf"), float("inf"), float("inf"), 1.])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("flush_denorm", [False, True])
@pytest.mark.parametrize("op", ["log2", "log"])
def test_log_log2_special_and_normal_values(op, flush_denorm):
    vals = [2.0**-126, 0.5, 1.0, 2.0, 8.0, 0.0, float("inf"), -1.0, float("nan")]
    x = torch.tensor(vals, dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)
    kernel = math_kernel[(1,)](x, out, x.numel(), op, 256, allow_flush_denorm=flush_denorm)
    assert "llvm.amdgcn.log.f32" in kernel.asm["llir"]
    assert "__ocml_log" not in kernel.asm["llir"]
    ref_input = torch.tensor(vals, dtype=torch.float64)
    ref = ref_input.log2() if op == "log2" else ref_input.log()
    rtol = 2e-7 if op == "log2" else 3e-7
    torch.testing.assert_close(out.cpu(), ref.float(), rtol=rtol, atol=0, equal_nan=True)


@pytest.mark.parametrize("flush_denorm", [None, False, True])
def test_libdevice_rsqrt_ftz_option(flush_denorm):
    # Transfer integer bits to the GPU before viewing them as FP32 so CPU DAZ
    # cannot flush the input. rsqrt(2**-148) = 2**74, exactly representable.
    x = torch.tensor([2, 0x3F800000], dtype=torch.int32).cuda().view(torch.float32)
    out = torch.empty_like(x)
    options = {} if flush_denorm is None else {"allow_flush_denorm": flush_denorm}
    math_kernel[(1,)](x, out, x.numel(), "libdevice_rsqrt", 256, **options)
    expected = torch.tensor([float("inf") if flush_denorm else 2.0**74, 1.0])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_exp2_preserves_subnormal_outputs():
    # Regression for the global AICC approximation flag bypassing the
    # non-FTZ lowering of llvm.exp2.f32. Powers of two have exact FP32 bits.
    x = torch.tensor([-149., -148., -127., -126., -125., 0.], device="cuda")
    out = torch.empty_like(x)
    kernel = math_kernel[(1,)](x, out, x.numel(), "exp2", 256, allow_flush_denorm=False)
    assert "llvm.exp2.f32" in kernel.asm["llir"]
    expected_bits = torch.tensor([1, 2, 0x00400000, 0x00800000, 0x01000000, 0x3f800000], dtype=torch.int32)
    # Compare integer bits so CPU FTZ/DAZ cannot hide flushed GPU results.
    torch.testing.assert_close(out.cpu().view(torch.int32), expected_bits, rtol=0, atol=0)


def test_ftz_option_parsing_and_cache():
    from dataclasses import asdict
    from triton.backends.hcu.compiler import HIPBackend
    backend = HIPBackend(triton.runtime.driver.active.get_current_target())
    omitted = backend.parse_options({})
    explicit_false = backend.parse_options({"allow_flush_denorm": False})
    explicit_true = backend.parse_options({"allow_flush_denorm": True})
    assert omitted.allow_flush_denorm is False
    assert omitted.allow_flush_denorm_explicitly_set is False
    assert explicit_false.allow_flush_denorm_explicitly_set is True
    assert explicit_true.allow_flush_denorm_explicitly_set is True
    assert omitted.hash() != explicit_false.hash()
    for opts in (omitted, explicit_false, explicit_true):
        assert backend.parse_options(asdict(opts)).hash() == opts.hash()
