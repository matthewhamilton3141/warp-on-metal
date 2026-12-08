"""warp_metal.torch_interop: Metal kernels on torch "mps" tensors, zero-copy, with the two queues ordered."""
import numpy as np
import pytest
import warp as wp

torch = pytest.importorskip("torch")
if not torch.backends.mps.is_available():
    pytest.skip("torch MPS not available", allow_module_level=True)

import warp_metal as wm  # noqa: E402
from warp_metal import torch_interop as ti  # noqa: E402


@wp.kernel
def axpy(a: float, x: wp.array(dtype=float), y: wp.array(dtype=float)):
    i = wp.tid()
    y[i] = a * x[i] + y[i]


@wp.kernel
def lift(p: wp.array(dtype=wp.vec3), dy: float):
    i = wp.tid()
    p[i] = p[i] + wp.vec3(0.0, dy, 0.0)


@pytest.fixture(autouse=True, params=["shared_queue", "cpu_waits"])
def ordered(request):
    """Every test runs both ways: Warp on PyTorch's queue (the default) and on its own, ordered by waits."""
    shared = request.param == "shared_queue"
    ti.enable(shared_queue=shared)
    assert (ti._shared is not None) == shared, "the PyTorch queue bridge did not load"
    yield shared
    ti.disable()


def test_round_trip_in_place():
    x = torch.arange(1000, dtype=torch.float32, device="mps")
    y = torch.ones(1000, dtype=torch.float32, device="mps")
    wm.launch(axpy, 1000, inputs=[2.0, ti.from_torch(x), ti.from_torch(y)])
    # a torch op right after the launch must see its result (torch waits for Metal)
    np.testing.assert_allclose((y * 1.0).cpu().numpy(), 2.0 * np.arange(1000) + 1.0)


def test_torch_write_then_metal_read():
    x = torch.zeros(4096, dtype=torch.float32, device="mps")
    y = torch.zeros(4096, dtype=torch.float32, device="mps")
    xa, ya = ti.from_torch(x), ti.from_torch(y)
    for k in range(5):
        x.fill_(float(k + 1))  # queued on torch's queue; the next launch must wait for it
        wm.launch(axpy, 4096, inputs=[1.0, xa, ya])
    np.testing.assert_allclose(y.cpu().numpy(), np.full(4096, 15.0))


def test_vec3_view_with_offset():
    base = torch.zeros(10, 3, dtype=torch.float32, device="mps")
    view = base[4:]  # a non-zero storage offset
    wm.launch(lift, 6, inputs=[ti.from_torch(view, dtype=wp.vec3), 0.5])
    out = base.cpu().numpy()
    np.testing.assert_allclose(out[:4], 0.0)
    np.testing.assert_allclose(out[4:, 1], 0.5)
    np.testing.assert_allclose(out[4:, [0, 2]], 0.0)


def test_empty_tensor():
    a = ti.from_torch(torch.zeros(0, dtype=torch.float32, device="mps"))
    assert a.shape == (0,)


@wp.kernel
def fill7(y: wp.array(dtype=float)):
    y[wp.tid()] = 7.0


def test_metadata_views_and_empty_do_not_wait():
    """Describing a tensor, viewing it or allocating an empty one queues no GPU work: no queue waits."""
    x = torch.zeros(4096, dtype=torch.float32, device="mps")
    torch.mps.synchronize()
    wm.launch(fill7, 4096, inputs=[ti.from_torch(x)])
    assert wm.runtime._stream.busy
    v = x.reshape(64, 64)[3:5, None, ...].unsqueeze(0).squeeze(0)
    ti.from_torch(v[0, 0])
    _ = (x.shape, x.dtype, x.device, x.stride(), x.numel(), x.data_ptr(), x.detach(), x.view(-1, 2), x.unbind(0)[0])
    torch.empty(16, device="mps"), torch.empty_like(x), x.new_empty(3)
    assert wm.runtime._stream.busy, "a call that queues no GPU work waited for Metal"
    assert not ti._torch_dirty, "a call that queues no GPU work was counted as torch work"
    np.testing.assert_allclose((v * 1.0).cpu().numpy(), 7.0)  # a real read still waits


def test_zeros_while_metal_busy_are_zero():
    """torch.zeros while a launch is in flight: zeroed on Warp's queue after that launch, even when the
    allocator hands back the memory the launch is still writing."""
    n = 1 << 20
    for make in (lambda: torch.zeros(n, device="mps"), lambda: torch.zeros_like(keep),
                 lambda: keep.new_zeros(n), lambda: torch.zeros(n + 1, dtype=torch.bool, device="mps")):
        keep = torch.empty(n, device="mps")
        y = torch.empty(n, device="mps")
        wm.launch(fill7, n, inputs=[ti.from_torch(y)])
        del y  # its block may come straight back from the caching allocator
        z = make()
        assert not z.any().item()


@wp.kernel
def fill_value(y: wp.array(dtype=float), v: float):
    y[wp.tid()] = v


def test_copying_ops_still_wait():
    """Advanced indexing and reshape of a non-contiguous tensor copy on torch's queue: they wait for Metal."""
    x = torch.zeros(8, 8, dtype=torch.float32, device="mps")
    idx = torch.tensor([1, 3], device="mps")
    xa = ti.from_torch(x.view(-1))
    torch.mps.synchronize()
    wm.launch(fill_value, 64, inputs=[xa, 7.0])
    picked = x[idx]  # gathers on torch's queue: must run after the launch
    torch.mps.synchronize()  # run torch's queue now (it commits lazily, which would hide a missing wait)
    wm.launch(fill_value, 64, inputs=[xa, 9.0])
    flat = x.t().reshape(-1)  # x.t() is not contiguous, so this copies
    torch.mps.synchronize()
    np.testing.assert_allclose(picked.cpu().numpy(), 7.0)
    np.testing.assert_allclose(flat.cpu().numpy(), 9.0)


def test_shared_queue_hand_offs_do_not_wait(ordered, monkeypatch):
    """On PyTorch's queue, alternating torch ops and launches commits instead of waiting, and stays ordered."""
    if not ordered:
        pytest.skip("shared queue only")
    waits = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: waits.append("torch"))
    monkeypatch.setattr(wm.runtime, "synchronize", lambda: waits.append("warp"))
    x = torch.zeros(4096, dtype=torch.float32, device="mps")
    y = torch.zeros(4096, dtype=torch.float32, device="mps")
    xa, ya = ti.from_torch(x), ti.from_torch(y)
    for k in range(20):
        x.add_(1.0)  # torch: x = k + 1
        wm.launch(axpy, 4096, inputs=[1.0, xa, ya])  # Warp: y += x
        y.mul_(0.5)  # torch reads Warp's result
    assert not waits, waits
    monkeypatch.undo()
    expect = 0.0
    for k in range(20):
        expect = (expect + k + 1) * 0.5
    np.testing.assert_allclose(y.cpu().numpy(), expect, rtol=1e-6)


def test_synchronize_all_waits_for_torch():
    """Host code after synchronize_all() (Warp's CPU BVH refit) sees torch's writes, which no launch followed."""
    n = 1 << 22
    x = torch.zeros(n, dtype=torch.float32, device="mps")
    xa = ti.from_torch(x)
    torch.mps.synchronize()
    for k in range(1, 6):
        x.add_(1.0).mul_(2.0)  # queued on torch's side only
        wm.runtime.synchronize_all()
        host = wm.runtime._np_view(xa)
        assert host[0] == host[-1] == float(2 ** (k + 1) - 2), (k, host[0], host[-1])
