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


@pytest.fixture(autouse=True)
def ordered():
    ti.enable()
    yield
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
