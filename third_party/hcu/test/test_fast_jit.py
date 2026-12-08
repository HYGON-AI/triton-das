import os
import pytest
import json
import torch
import tempfile

os.environ["TRITON_FAST_JIT"] = "1"
import triton
import triton.language as tl
from triton.backends.hcu.jit import (
    FastJITFunction, get_saved_kernel_cache_hash, get_saved_kernel_cache_dir
)
from triton.runtime.jit import JITFunction

import triton.backends.hcu.jit as hcu_jit
from triton.compiler.compiler import CompiledKernel

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon._runtime import GluonJITFunction
    HAS_GLUON = True
except ImportError:
    HAS_GLUON = False

FastGluonJITFunction = getattr(hcu_jit, "FastGluonJITFunction", None)

needs_gluon = pytest.mark.skipif(
    not HAS_GLUON or FastGluonJITFunction is None,
    reason="triton without gluon / gluon fast jit",
)


def _warp_size():
    return triton.runtime.driver.active.get_current_target().warp_size


@pytest.mark.parametrize('device', ['cuda'])
def test_fast_jit(device):

    @triton.jit
    def add_kernel_utils(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    fn = add_kernel_utils

    x = torch.randn(4, device=device)
    y = torch.randn(4, device=device)
    out = torch.zeros_like(x)
    # compile kernel by triton.jit
    fn[(4, )](x, y, out, 4, 4)

    fpath = f"{get_saved_kernel_cache_dir()}/add_kernel_utils-{get_saved_kernel_cache_hash(fn)}.json"
    assert os.path.isfile(fpath)

    with open(fpath) as fp:
        data = json.load(fp)['cache']

    keys = list(data.keys())
    assert len(keys) == 1

    assert keys[0] == "(torch.float32, torch.float32, torch.float32, 4, 4)"

    out2 = torch.zeros_like(out)
    # launch kernel with triton.jit
    fn[(4, )](x, y, out2, 4, 4)
    triton.testing.assert_close(out2, x + y)


@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('kwargs', [{}, {'BLOCK_SIZE': 4}, {'BLOCK_SIZE': 4, 'num_warps': 2}])
def test_jit_key(monkeypatch, device, kwargs):
    monkeypatch.setenv("TRITON_CACHE_DIR", tempfile.mkdtemp())

    @triton.jit()
    def add_kernel_key(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr" = 4,
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    fn = add_kernel_key

    x = torch.randn(4, device=device)
    y = torch.randn(4, device=device)
    out = torch.zeros_like(x)
    fn[(4, )](x, y, out, 4, **kwargs)

    fpath = f"{get_saved_kernel_cache_dir()}/add_kernel_key-{get_saved_kernel_cache_hash(fn)}.json"
    assert os.path.isfile(fpath)

    with open(fpath) as fp:
        data = json.load(fp)['cache']

    keys = list(data.keys())
    assert len(keys) == 1

    if len(kwargs) > 1:
        assert keys[0] == "(torch.float32, torch.float32, torch.float32, 4, 4, 'num_warps=2')"
    else:
        assert keys[0] == "(torch.float32, torch.float32, torch.float32, 4, 4)"


# @pytest.mark.parametrize('device', ['cuda'])
# def test_empty_metadata(monkeypatch, device):
#     monkeypatch.setenv("TRITON_CACHE_DIR", tempfile.mkdtemp())

#     @triton.jit
#     def add_kernel_empty_metadata(
#         in_ptr0,
#         in_ptr1,
#         out_ptr,
#         n_elements,
#         BLOCK_SIZE: "tl.constexpr",
#     ):
#         pid = tl.program_id(axis=0)
#         block_start = pid * BLOCK_SIZE
#         offsets = block_start + tl.arange(0, BLOCK_SIZE)
#         mask = offsets < n_elements
#         x = tl.load(in_ptr0 + offsets, mask=mask)
#         y = tl.load(in_ptr1 + offsets, mask=mask)
#         output = x + y
#         tl.store(out_ptr + offsets, output, mask=mask)

#     fn = add_kernel_empty_metadata

#     x = torch.randn(4, device=device)
#     y = torch.randn(4, device=device)
#     out = torch.zeros_like(x)

#     kern_key = fn.get_key(key={'in_ptr0': str(x.dtype), 'in_ptr1': str(y.dtype),
#                            'out_ptr': str(out.dtype), 'n_elements': 4, 'BLOCK_SIZE': 4})
#     fn.saved_kernel_cache = {}
#     fn.saved_kernel_cache[kern_key] = "empty_path"

#     # compile and overwrite the kernel path
#     fn[(4, )](x, y, out, 4, 4)
#     triton.testing.assert_close(out, x + y)
#     assert fn.saved_kernel_cache[kern_key] != "empty_path"


@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('fast', ['1', '0'])
def test_jit(monkeypatch, device, fast):
    monkeypatch.setenv("TRITON_FAST_JIT", fast)

    @triton.jit
    def add_kernel(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    x = torch.randn(4, device=device)
    y = torch.randn(4, device=device)
    out = torch.zeros_like(x)
    add_kernel[(4, )](x, y, out, 4, 4)
    triton.testing.assert_close(out, x + y)

    out = torch.zeros_like(x)
    add_kernel[(4, )](x, y, out, 4, 4)
    triton.testing.assert_close(out, x + y)

    if fast == "1":
        assert isinstance(add_kernel, FastJITFunction)
    else:
        assert isinstance(add_kernel, JITFunction)


@pytest.mark.parametrize('device', ['cuda'])
def test_key_change(monkeypatch, device):
    keys = []

    @triton.jit
    def _add_kernel(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    keys.append(_add_kernel.saved_cache_key)

    @triton.jit
    def _add_kernel_change_sig(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
        NOP: "tl.constexpr" = 0,
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    keys.append(_add_kernel_change_sig.saved_cache_key)

    @triton.jit
    def _add_kernel_change_code(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x - y
        tl.store(out_ptr + offsets, output, mask=mask)

    keys.append(_add_kernel_change_code.saved_cache_key)

    monkeypatch.setenv("AMDGCN_ENABLE_DUMP", "1")

    @triton.jit
    def _add_kernel_change_env(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    keys.append(_add_kernel_change_env.saved_cache_key)

    assert len(keys) == len(set(keys))


@pytest.mark.parametrize('device', ['cuda'])
def test_fast_jit_err_json_file(device):

    @triton.jit
    def add_kernel_utils_err_json(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    fn = add_kernel_utils_err_json

    fpath = f"{get_saved_kernel_cache_dir()}/add_kernel_utils_err_json-{get_saved_kernel_cache_hash(fn)}.json"
    with open(fpath, "w") as fp:
        fp.write("not JSON format")

    x = torch.randn(4, device=device)
    y = torch.randn(4, device=device)
    out = torch.zeros_like(x)
    # compile kernel by triton.jit
    fn[(4, )](x, y, out, 4, 4)
    triton.testing.assert_close(out, x + y)


@pytest.mark.parametrize('device', ['cuda'])
def test_fast_jit_auto_do_not_specialize(monkeypatch, device):

    @triton.jit
    def add_kernel_do_not_specialize(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: "tl.constexpr",
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    fn = add_kernel_do_not_specialize

    x = torch.randn(4, device=device)
    y = torch.randn(4, device=device)
    out = torch.zeros_like(x)
    kernels = set()
    # compile kernel by triton.jit
    # TRITON_AUTO_SPECIALIZE_THRESHOLD=0, disable auto-do-not-specialize
    fn[(4, )](x, y, out, 4, 4)
    fn[(4, )](x, y, out, 8, 4)
    fn[(4, )](x, y, out, 12, 4)
    fn[(4, )](x, y, out, 32, 4)
    triton.testing.assert_close(out, x + y)
    fn[(4, )](x, y, out, 64, 4)
    fn[(4, )](x, y, out, 128, 4)
    assert len(fn._dns_set) == 0, f"TRITON_AUTO_SPECIALIZE_THRESHOLD=0 by default, so no auto do-not-specialize should be triggered!"

    monkeypatch.setenv("TRITON_AUTO_DNS_THRESHOLD", "5")

    fn = triton.jit(add_kernel_do_not_specialize.fn)
    fn[(4, )](x, y, out, 4, 8)
    fn[(4, )](x, y, out, 4, 16)
    fn[(4, )](x, y, out, 4, 32)
    fn[(4, )](x, y, out, 4, 64)
    fn[(4, )](x, y, out, 4, 128)
    assert len(fn._dns_set) == 0 and 'BLOCK_SIZE' not in fn._dns_value_history, f"constexpr BLOCK_SIZE should not be triggered auto do-not-specialize!"
    triton.testing.assert_close(out, x + y)

    # TRITON_AUTO_SPECIALIZE_THRESHOLD=5, n_elements has now accumulated 5 distinct values,
    # so it do-not-specialize
    fn[(4, )](x, y, out, 8, 16)
    fn[(4, )](x, y, out, 16, 16)
    fn[(4, )](x, y, out, 32, 32)
    kernels = set()
    kernels.add(fn[(4, )](x, y, out, 64, 64).metadata.hash) # the new kernel
    assert len(fn._dns_set) == 1 and list(fn._dns_set) == ['n_elements'], f"do-not-specialize arg != ['n_elements']!"

    new_kernels = set()
    new_kernels.add(fn[(4, )](x, y, out, 7, 64).metadata.hash)
    new_kernels.add(fn[(4, )](x, y, out, 111, 64).metadata.hash)
    new_kernels.add(fn[(4, )](x, y, out, 100, 64).metadata.hash)
    triton.testing.assert_close(out, x + y)
    assert len(kernels) == len(new_kernels) == 1, f"No new kernel should be generation after auto do-not-specialize!"
    assert kernels == new_kernels


@pytest.mark.parametrize('device', ['cuda'])
def test_fast_jit_autotune(monkeypatch, device):
    configs = [triton.Config(kwargs={'BLOCK_SIZE': 8}), triton.Config(kwargs={'BLOCK_SIZE': 16})]

    def _kernel_fast_jit_autotune(src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N) + 1
        tl.store(src + offsets, x, mask=offsets < N)

    Ns = 2
    fn = triton.autotune(configs=configs, key=['N'], restore_value=['src'])(
            triton.jit(_kernel_fast_jit_autotune))
    for i in range(6):
        N = Ns ** i
        src = torch.zeros(N, device=device)
        grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
        fn[grid](src, N)
        triton.testing.assert_close(src, torch.ones_like(src))
    assert len(fn.fn._dns_set) == 0


    monkeypatch.setenv("TRITON_HCUTUNE", "1")
    fn = triton.autotune(configs=configs, key=['N'], restore_value=['src'])(
            triton.jit(_kernel_fast_jit_autotune))
    for i in range(6):
        N = Ns ** i
        src = torch.zeros(N, device=device)
        grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
        fn[grid](src, N)
        triton.testing.assert_close(src, torch.ones_like(src))
    assert len(fn.fn._dns_set) == 0

    monkeypatch.setenv("TRITON_AUTO_DNS_THRESHOLD", "3")
    fn = triton.autotune(configs=configs, key=['N'], restore_value=['src'])(
            triton.jit(_kernel_fast_jit_autotune))
    for i in range(6):
        N = Ns ** i
        src = torch.zeros(N, device=device)
        grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
        fn[grid](src, N)
        triton.testing.assert_close(src, torch.ones_like(src))
    assert len(fn.fn._dns_set) == 1 and str(fn.fn._dns_set) == "{'N'}", f"N should be triggered auto do-not-specialize!"


@needs_gluon
@pytest.mark.parametrize('device', ['cuda'])
def test_fast_gluon_jit_type(device):
    @gluon.jit
    def gluon_add_kernel_type(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: gl.constexpr,
        THREADS: gl.constexpr,
    ):
        layout: gl.constexpr = gl.BlockedLayout([1], [THREADS], [4], [0])
        offsets = gl.program_id(0) * BLOCK_SIZE + gl.arange(0, BLOCK_SIZE, layout=layout)
        mask = offsets < n_elements
        x = gl.load(in_ptr0 + offsets, mask=mask)
        y = gl.load(in_ptr1 + offsets, mask=mask)
        gl.store(out_ptr + offsets, x + y, mask=mask)

    fn = gluon_add_kernel_type

    assert isinstance(fn, FastGluonJITFunction)
    assert isinstance(fn, FastJITFunction)
    assert isinstance(fn, GluonJITFunction)
    assert isinstance(fn, JITFunction)
    assert fn.is_gluon()

    # MRO 顺序：FastJIT 在 GluonJIT 之前，fallback 的 super() 才会落到 GluonJITFunction
    mro = FastGluonJITFunction.__mro__
    assert mro.index(FastJITFunction) < mro.index(GluonJITFunction) < mro.index(JITFunction)

    # triton.jit 与 gluon.jit 互不污染
    @triton.jit
    def triton_add_kernel_type(x_ptr, n, BLOCK_SIZE: "tl.constexpr"):
        pass

    assert isinstance(triton_add_kernel_type, FastJITFunction)
    assert not isinstance(triton_add_kernel_type, GluonJITFunction)
    assert not triton_add_kernel_type.is_gluon()
    assert fn.saved_cache_key != triton_add_kernel_type.saved_cache_key


@needs_gluon
@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('n', [1, 100, 1000, 4096])
def test_fast_gluon_jit_correctness(monkeypatch, device, dtype, n):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 not supported")
    monkeypatch.setenv("TRITON_CACHE_DIR", tempfile.mkdtemp())

    @gluon.jit
    def gluon_add_kernel(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: gl.constexpr,
        THREADS: gl.constexpr,
    ):
        layout: gl.constexpr = gl.BlockedLayout([1], [THREADS], [4], [0])
        offsets = gl.program_id(0) * BLOCK_SIZE + gl.arange(0, BLOCK_SIZE, layout=layout)
        mask = offsets < n_elements
        x = gl.load(in_ptr0 + offsets, mask=mask)
        y = gl.load(in_ptr1 + offsets, mask=mask)
        gl.store(out_ptr + offsets, x + y, mask=mask)

    fn = gluon_add_kernel
    assert isinstance(fn, FastGluonJITFunction)

    threads = _warp_size()
    block = threads * 4  # 4 warps * 每线程 1 个元素
    grid = (triton.cdiv(n, block), )

    x = torch.randn(n, device=device).to(dtype)
    y = torch.randn(n, device=device).to(dtype)

    # 第一次：saved cache 未命中 -> fallback 到 GluonJITFunction.run 编译并落盘
    out = torch.zeros_like(x)
    kernel = fn[grid](x, y, out, n, BLOCK_SIZE=block, THREADS=threads)
    assert out.dtype == dtype
    assert isinstance(kernel, CompiledKernel)
    assert type(kernel.src).__name__ == "GluonASTSource"
    triton.testing.assert_close(out, x + y)

    fpath = f"{get_saved_kernel_cache_dir()}/{fn.saved_cache_key}.json"
    assert os.path.isfile(fpath)
    with open(fpath) as fp:
        data = json.load(fp)['cache']
    keys = list(data.keys())
    assert len(keys) == 1
    assert keys[0].startswith(f"({dtype}, {dtype}, {dtype}")

    # 第二次：必须命中 saved kernel，不允许再 fallback
    def _no_fallback(*args, **kwargs):
        pytest.fail("fell back to GluonJITFunction, saved kernel was not used")

    monkeypatch.setattr(fn, "fallback", _no_fallback)
    out2 = torch.zeros_like(x)
    kernel2 = fn[grid](x, y, out2, n, BLOCK_SIZE=block, THREADS=threads)
    assert out2.dtype == dtype
    assert isinstance(kernel2, CompiledKernel)
    assert type(kernel2.src).__name__ == "GluonASTSource"
    triton.testing.assert_close(out2, x + y)


# 模块级的未装饰函数：两次 jit() 用同一个 fn，saved_cache_key 一定相同
def _saved_triton_add_impl(
    in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: "tl.constexpr",
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


if HAS_GLUON:
    def _saved_gluon_add_impl(
        in_ptr0, in_ptr1, out_ptr, n_elements,
        BLOCK_SIZE: gl.constexpr, THREADS: gl.constexpr,
    ):
        layout: gl.constexpr = gl.BlockedLayout([1], [THREADS], [4], [0])
        offsets = gl.program_id(0) * BLOCK_SIZE + gl.arange(0, BLOCK_SIZE, layout=layout)
        mask = offsets < n_elements
        x = gl.load(in_ptr0 + offsets, mask=mask)
        y = gl.load(in_ptr1 + offsets, mask=mask)
        gl.store(out_ptr + offsets, x + y, mask=mask)


def _make_and_launch(kind, x, y, out):
    """按 kind 创建一个新的 fast jit 实例并启动，返回 (fn, kernel)。"""
    n = x.numel()
    if kind == "triton":
        fn = triton.jit(_saved_triton_add_impl)
        block = 256
        kernel = fn[(triton.cdiv(n, block), )](x, y, out, n, block)
    else:
        fn = gluon.jit(_saved_gluon_add_impl)
        threads = _warp_size()
        block = threads * 4
        kernel = fn[(triton.cdiv(n, block), )](x, y, out, n, BLOCK_SIZE=block, THREADS=threads)
    return fn, kernel


def _launch_existing(kind, fn, x, y, out):
    n = x.numel()
    if kind == "triton":
        block = 256
        return fn[(triton.cdiv(n, block), )](x, y, out, n, block)
    threads = _warp_size()
    block = threads * 4
    return fn[(triton.cdiv(n, block), )](x, y, out, n, BLOCK_SIZE=block, THREADS=threads)


@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
@pytest.mark.parametrize('kind', [
    'triton',
    pytest.param('gluon', marks=needs_gluon),
])
def test_fast_jit_load_saved_kernel(monkeypatch, device, dtype, kind):
    # 1. 清空 cache：全新的 triton cache 目录（saved_kernel 也在其下）+ 清空进程内 kernel 缓存
    monkeypatch.setenv("TRITON_CACHE_DIR", tempfile.mkdtemp())
    FastJITFunction.kernel_cache.clear()

    n = 1000
    x = torch.randn(n, device=device).to(dtype)
    y = torch.randn(n, device=device).to(dtype)
    expected_cls = FastGluonJITFunction if kind == "gluon" else FastJITFunction
    expected_src = "GluonASTSource" if kind == "gluon" else "ASTSource"

    # 2. 第一次：未命中 -> fallback 编译并落盘，对比 reference
    out1 = torch.zeros_like(x)
    fn1, kernel1 = _make_and_launch(kind, x, y, out1)
    assert type(fn1) is expected_cls
    assert out1.dtype == dtype
    triton.testing.assert_close(out1, x + y)

    fpath = f"{get_saved_kernel_cache_dir()}/{fn1.saved_cache_key}.json"
    assert os.path.isfile(fpath)
    with open(fpath) as fp:
        data = json.load(fp)['cache']
    assert len(data) == 1
    assert list(data.keys())[0].startswith(f"({dtype}, {dtype}, {dtype}")

    # 3. 模拟新进程：清空进程内缓存，新实例必须从磁盘 JSON 读到 saved kernel
    FastJITFunction.kernel_cache.clear()

    def _no_fallback(*args, **kwargs):
        pytest.fail("fell back to jit, saved kernel was not loaded")

    monkeypatch.setattr(FastJITFunction, "fallback", _no_fallback)

    out2 = torch.zeros_like(x)
    # 先构造实例，检查 __init__ 里读 JSON 的结果，再启动
    if kind == "triton":
        fn2 = triton.jit(_saved_triton_add_impl)
    else:
        fn2 = gluon.jit(_saved_gluon_add_impl)
    assert type(fn2) is expected_cls
    assert fn2.saved_cache_key == fn1.saved_cache_key
    assert len(fn2.saved_kernel_cache) == 1

    fn2_out = torch.zeros_like(x)
    fn2_kernel = _launch_existing(kind, fn2, x, y, fn2_out)

    # 4. 加载得到的 CompiledKernel 的类型与计算结果
    assert isinstance(fn2_kernel, CompiledKernel)
    assert type(fn2_kernel.src).__name__ == expected_src
    assert len(FastJITFunction.kernel_cache) == 1
    assert fn2_out.dtype == dtype
    triton.testing.assert_close(fn2_out, x + y)
