import os
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler import HIPBackend
from triton.backends.hcu import driver as hcu_driver
from triton.backends.hcu.driver import HCULauncher


def test_pdl_options():
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    default = backend.parse_options({})
    assert default.launch_pdl is False
    assert default.hash() == backend.parse_options({'launch_pdl': False}).hash()
    assert default.hash() != backend.parse_options({'launch_pdl': True}).hash()
    with pytest.raises(TypeError, match='launch_pdl'):
        backend.parse_options({'launch_pdl': 'false'})


def test_pdl_preserves_cluster_arch_check():
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    with pytest.raises(ValueError, match='num_ctas > 1 not supported'):
        backend.parse_options({'launch_pdl': True, 'num_ctas': 2})


@pytest.mark.parametrize('enabled', [False, True])
def test_pdl_launcher_arguments(monkeypatch, enabled):
    # Exercise the Python launcher and descriptor wrapper without a HIP device.
    calls = []
    monkeypatch.setattr(hcu_driver, '_get_path_to_hip_runtime_dylib', lambda: 'test-hip')
    monkeypatch.setattr(hcu_driver, 'compile_module_from_src',
                        lambda **kwargs: SimpleNamespace(launch=lambda *args: calls.append(args)))
    kernel_metadata = (1, 1, 4)
    descriptor = object()

    def expand(arg, meta, desc_meta):
        assert arg is descriptor and meta is kernel_metadata
        return [101, 102]

    monkeypatch.setattr(hcu_driver, 'make_tensordesc_arg', expand)
    src = SimpleNamespace(constants={}, signature={(0,): 'tensordesc<fp32[16, 16]>', (1,): 'i32'})
    metadata = SimpleNamespace(warp_size=64, launch_pdl=enabled, num_ctas=1, launch_cooperative_grid=False,
                               profile_scratch_size=0, profile_scratch_align=1)
    launcher = HCULauncher(src, metadata)
    stream, function = 1234, 5678
    launcher(2, 1, 1, stream, function, kernel_metadata, None, None, None, descriptor, 7)
    assert calls == [(False, enabled, 2, 1, 1, stream, function, None, kernel_metadata, None, None, None, None,
                      101, 102, 7)]


@triton.jit
def _cuda_wait():
    tl.extra.cuda.gdc_wait()


def test_pdl_rejects_cuda_wait():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip('requires an HCU device')
    with pytest.raises(ValueError, match='griddepcontrol'):
        _cuda_wait.warmup(grid=(1,), launch_pdl=True)


@triton.jit
def _producer(data, ready, tag):
    i = tl.program_id(0)
    value = i + tag
    for _ in range(32768):
        value = ((value ^ (value >> 3)) * 17 + 3) & 65535
    tl.store(data + i, value)
    # Publish this program's scalar payload after its store completes.
    tl.debug_barrier()
    tl.atomic_xchg(ready + i, tag, sem='release', scope='gpu')


@triton.jit
def _wait_for_tag(flag, tag, MAX_POLLS: tl.constexpr = 65536):
    # Bound polling so a missing or stale publication fails the test.
    seen = tl.atomic_add(flag, 0, sem='acquire', scope='gpu')
    polls = 1
    while (seen != tag) & (polls < MAX_POLLS):
        seen = tl.atomic_add(flag, 0, sem='acquire', scope='gpu')
        polls += 1
    tl.debug_barrier()
    return seen == tag


@triton.jit
def _consumer(data, ready, output, early, tag):
    i = tl.program_id(0)
    seen = tl.atomic_add(ready + i, 0, sem='acquire', scope='gpu')
    tl.store(early + i, seen != tag)
    prepared = i * 31 + tag
    for _ in range(8192):
        prepared = ((prepared ^ (prepared >> 3)) * 17 + 3) & 65535
    ok = _wait_for_tag(ready + i, tag)
    value = tl.load(data + i, mask=ok, other=0)
    tl.store(output + i, tl.where(ok, value + prepared, -1))


@triton.jit
def _wait_once(data, ready, output, tag):
    i = tl.program_id(0)
    ok = _wait_for_tag(ready + i, tag, MAX_POLLS=1)
    tl.store(output + i, tl.load(data + i, mask=ok, other=-1))


def test_pdl_timeout_and_stale_tag():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip('requires an HCU device')
    data, ready, output = torch.tensor([[12, 13, 14], [0, 6, 7], [0, 0, 0]], device='cuda', dtype=torch.int32)
    _wait_once[(3,)](data, ready, output, 7, num_warps=1)
    assert output.tolist() == [-1, -1, 14]


@pytest.mark.skipif(os.getenv('HIP_ENABLE_PDL') != 'true', reason='requires a PDL-enabled DTK runtime')
@pytest.mark.parametrize('cooperative', [False, True])
def test_pdl_pair(cooperative):
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip('requires an HCU device')
    with torch.cuda.stream(torch.cuda.Stream()):
        _check_pairs(cooperative)


def _mix(value, count):
    for _ in range(count):
        value = ((value ^ (value >> 3)) * 17 + 3) & 65535
    return value


def _check_pairs(cooperative):
    n = 8
    data, ready, output, early = torch.zeros((4, n), device='cuda', dtype=torch.int32)
    torch.cuda.synchronize()
    for tag, enabled in enumerate((False, True, False, True, True, True), start=2):
        options = dict(num_warps=1, launch_pdl=enabled, launch_cooperative_grid=cooperative)
        producer = _producer[(n,)](data, ready, tag, **options)
        consumer = _consumer[(n,)](data, ready, output, early, tag, **options)
        torch.cuda.synchronize()
        for kernel in (producer, consumer):
            assert kernel.metadata.launch_pdl is enabled
            assert kernel.metadata.launch_cooperative_grid is cooperative
        expected_data = [_mix(i + tag, 32768) for i in range(n)]
        assert ready.tolist() == [tag] * n
        assert data.tolist() == expected_data
        assert output.tolist() == [value + _mix(i * 31 + tag, 8192) for i, value in enumerate(expected_data)]
        # Early scheduling is optional, even when PDL is enabled.
        observed = early.sum().item()
        print(f'launch_pdl={enabled} cooperative={cooperative} early={observed}/{n}')
        if not enabled:
            assert observed == 0
        else:
            with pytest.raises(ValueError, match='XCD'):
                producer.run(n, 1, 1, 0, producer.function, xcd_metadata=object())
