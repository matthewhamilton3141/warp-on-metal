"""Unmodified Newton scenes on Metal through demo/newton_metal.py, checked against Warp's CPU backend."""
import math
import pathlib
import sys

import numpy as np
import pytest
import warp as wp

import warp_metal as wm

newton = pytest.importorskip("newton")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "demo"))
import newton_metal as nm  # noqa: E402


class _Holder:
    pass


def test_to_metal_keeps_views_into_moved_arrays():
    # Newton's Contacts.rigid_contact_count is contact_counters[0:1]: a kernel clears the counters, others
    # read the count. Moved separately, the two would stop sharing memory.
    h = _Holder()
    h.counters = wp.array(np.arange(8, dtype=np.int32), dtype=wp.int32, device="cpu")
    h.count = h.counters[0:1]
    h.tail = h.counters[4:]
    nm.to_metal(h)
    assert wm.is_metal_array(h.counters) and wm.is_metal_array(h.count) and wm.is_metal_array(h.tail)
    h.counters.zero_()
    wm.synchronize()
    assert h.count.numpy()[0] == 0 and h.tail.numpy().tolist() == [0, 0, 0, 0]


def test_quadrupeds_match_cpu():
    """Newton's basic_urdf (XPBD, contacts, joints; the narrow phase uses in-kernel arrays) under a
    moving joint-target input: contact counts equal every frame, positions within 1 mm."""
    robots = pytest.importorskip("robots")
    nm.route_launches()
    wave = dict(spacing=1.3, amp=0.55, omega=2 * math.pi * 0.9, k=0.45)
    cpu, gpu = robots.Field(16, False, wave), robots.Field(16, True, wave)
    for _ in range(40):
        cpu.step()
        gpu.step()
        assert (gpu.ex.contacts.rigid_contact_count.numpy()[0] == cpu.ex.contacts.rigid_contact_count.numpy()[0])
    err = np.abs(gpu.body_q()[:, :3] - cpu.body_q()[:, :3]).max()
    assert err < 1e-3, err
    assert not nm.cpu_only, nm.cpu_only  # every kernel compiled for Metal
