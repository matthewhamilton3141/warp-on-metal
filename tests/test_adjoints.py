"""Reverse mode on Metal: wp.Tape gradients on the Apple GPU vs the same Tape on Warp's CPU backend."""
import numpy as np
import pytest
import warp as wp

import warp_metal as wm
from adjoint_kernels import (
    NJ, Params, control_flow, ee_loss, fk_static, particle_step, position_loss, square_sum, struct_kernel,
    vec_atomic_sum,
)
from kernels import batched_fk

BACKENDS = ("cpu", "metal")


@pytest.fixture(autouse=True, scope="module")
def _installed():
    """device="metal" in wp.launch/wp.zeros and Tape recording of Metal launches."""
    was = bool(wm.runtime._installed)
    wm.install()
    yield
    if not was:
        wm.uninstall()


def arr(x, dtype, device, requires_grad=True):
    x = np.asarray(x)
    if device == "cpu":
        return wp.array(x, dtype=dtype, device="cpu", requires_grad=requires_grad)
    return wm.from_numpy(x, dtype, requires_grad=requires_grad)


def assert_close(metal, cpu, rtol=1e-4):
    metal, cpu = np.asarray(metal), np.asarray(cpu)
    scale = max(1.0, float(np.abs(cpu).max()))
    np.testing.assert_allclose(metal, cpu, rtol=rtol, atol=rtol * scale)


def both(fn):
    """Run fn(device) on Warp CPU and on Metal; returns (cpu_result, metal_result)."""
    out = {d: fn(d) for d in BACKENDS}
    wm.synchronize()
    return out["cpu"], out["metal"]


# ---------------------------------------------------------------- FK
rng = np.random.default_rng(3)
AXES = rng.standard_normal((NJ, 3)).astype(np.float32)
AXES /= np.linalg.norm(AXES, axis=1, keepdims=True)
OFFS = (rng.standard_normal((NJ, 3)) * 0.2).astype(np.float32)


@pytest.mark.parametrize("n", [1, 1000, 65536])
def test_fk_end_effector_loss_grad(n):
    q_np = rng.uniform(-np.pi, np.pi, (n, NJ)).astype(np.float32)
    target = wp.vec3(0.3, -0.2, 0.5)

    def run(device):
        q = arr(q_np, float, device)
        axes, offs = arr(AXES, wp.vec3, device, False), arr(OFFS, wp.vec3, device, False)
        ee = wp.zeros(n, dtype=wp.transform, device=device, requires_grad=True)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(fk_static, dim=n, inputs=[q, axes, offs], outputs=[ee], device=device)
            wp.launch(ee_loss, dim=n, inputs=[ee, target], outputs=[loss], device=device)
        tape.backward(loss)
        return loss.numpy().copy(), q.grad.numpy().copy()

    (lc, gc), (lm, gm) = both(run)
    assert_close(lm, lc)
    assert np.abs(gc).max() > 0
    assert_close(gm, gc)


def test_fk_dynamic_loop_grad():
    """tests/kernels.batched_fk loops over axes.shape[0] at runtime: Warp's dynamic-loop adjoint
    (reverse while-loop replay) must give the same numbers on Metal as on CPU."""
    n = 4096
    q_np = rng.uniform(-np.pi, np.pi, (n, NJ)).astype(np.float32)

    def run(device):
        q = arr(q_np, float, device)
        axes, offs = arr(AXES, wp.vec3, device), arr(OFFS, wp.vec3, device)
        ee = wp.zeros(n, dtype=wp.transform, device=device, requires_grad=True)
        iw = wp.zeros(n, dtype=wp.mat33, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(batched_fk, dim=n, inputs=[q, axes, offs, ee, iw], device=device)
        ee.grad.fill_(1.0)
        iw.grad.fill_(0.5)
        tape.backward()
        return q.grad.numpy().copy(), axes.grad.numpy().copy(), offs.grad.numpy().copy()

    cpu, metal = both(run)
    for c, m in zip(cpu, metal):
        assert_close(m, c, rtol=2e-4)


# ---------------------------------------------------------------- particle rollout
@pytest.mark.parametrize("n", [1, 5000])
def test_particle_rollout_grad(n):
    steps, dt, g = 8, 1.0 / 30.0, wp.vec3(0.0, -9.8, 0.0)
    x_np = (rng.random((n, 3)) * np.array([1, 0.3, 1])).astype(np.float32)
    v_np = rng.standard_normal((n, 3)).astype(np.float32)
    target = wp.vec3(0.5, 0.2, 0.5)

    def run(device):
        xs = [arr(x_np, wp.vec3, device)] + [wp.zeros(n, dtype=wp.vec3, device=device, requires_grad=True)
                                            for _ in range(steps)]
        vs = [arr(v_np, wp.vec3, device)] + [wp.zeros(n, dtype=wp.vec3, device=device, requires_grad=True)
                                            for _ in range(steps)]
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            for t in range(steps):
                wp.launch(particle_step, dim=n, inputs=[xs[t], vs[t], g, dt], outputs=[xs[t + 1], vs[t + 1]],
                          device=device)
            wp.launch(position_loss, dim=n, inputs=[xs[-1], target], outputs=[loss], device=device)
        tape.backward(loss)
        out = loss.numpy().copy(), xs[0].grad.numpy().copy(), vs[0].grad.numpy().copy()
        tape.zero()
        assert not np.any(xs[0].grad.numpy()) and not np.any(vs[0].grad.numpy())  # tape.zero() on this backend
        return out

    cpu, metal = both(run)
    for c, m in zip(cpu, metal):
        assert_close(m, c)


# ---------------------------------------------------------------- reductions
@pytest.mark.parametrize("n", [10, 1_000_000])
def test_atomic_reduction_grad(n):
    a_np = rng.standard_normal(n).astype(np.float32)

    def run(device):
        a = arr(a_np, float, device)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(square_sum, dim=n, inputs=[a], outputs=[loss], device=device)
        tape.backward(loss)
        return loss.numpy().copy(), a.grad.numpy().copy()

    (lc, gc), (lm, gm) = both(run)
    assert_close(lm, lc, rtol=1e-3)  # summation order differs (atomics)
    np.testing.assert_allclose(gm, 2 * a_np, rtol=1e-6)  # d/da sum a^2 = 2a, exactly
    assert_close(gm, gc)


def test_vec_atomic_grad():
    n = 4096
    a_np = rng.standard_normal((n, 3)).astype(np.float32)
    w_np = rng.standard_normal(n).astype(np.float32)
    seed = rng.standard_normal((4, 3)).astype(np.float32)

    def run(device):
        a, w = arr(a_np, wp.vec3, device), arr(w_np, float, device)
        out = wp.zeros(4, dtype=wp.vec3, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(vec_atomic_sum, dim=n, inputs=[a, w], outputs=[out], device=device)
        tape.backward(grads={out: arr(seed, wp.vec3, device, False)})
        return a.grad.numpy().copy(), w.grad.numpy().copy()

    cpu, metal = both(run)
    for c, m in zip(cpu, metal):
        assert_close(m, c)


# ---------------------------------------------------------------- control flow + funcs
def test_control_flow_grad():
    """Early kernel return, early returns in a @wp.func (goto labels in Warp's reverse code), a return
    inside a loop, a while loop with break/continue, and dynamic for-loops."""
    n = 2048
    a_np = (rng.standard_normal(n) * 1.5).astype(np.float32)
    b_np = rng.standard_normal((n, 3)).astype(np.float32)

    def run(device):
        a, b = arr(a_np, float, device), arr(b_np, wp.vec3, device)
        out = wp.zeros(n, dtype=float, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(control_flow, dim=n, inputs=[a, b, 5], outputs=[out], device=device)
        out.grad.fill_(1.0)
        tape.backward()
        return out.numpy().copy(), a.grad.numpy().copy(), b.grad.numpy().copy()

    cpu, metal = both(run)
    assert np.abs(cpu[1]).max() > 0
    for c, m in zip(cpu, metal):
        assert_close(m, c)


# ---------------------------------------------------------------- struct argument
def test_struct_arg_grad():
    n = 1000
    w_np = rng.standard_normal(n).astype(np.float32)
    x_np = rng.standard_normal(n).astype(np.float32)

    def run(device):
        p = Params()
        p.w = arr(w_np, float, device)
        p.scale = 1.7
        x = arr(x_np, float, device)
        out = wp.zeros(n, dtype=float, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(struct_kernel, dim=n, inputs=[p, x], outputs=[out], device=device)
        out.grad.fill_(1.0)
        tape.backward()
        return p.w.grad.numpy().copy(), x.grad.numpy().copy()

    (gwc, gxc), (gwm, gxm) = both(run)
    np.testing.assert_allclose(gwm, x_np * 1.7 + np.cos(w_np), rtol=1e-5, atol=1e-5)
    assert_close(gwm, gwc)
    assert_close(gxm, gxc)


# ---------------------------------------------------------------- Warp's own optim example
def test_fluid_checkpoint_optimization():
    """A few gradient-descent iterations on the initial velocity of Warp's differentiable 2D fluid
    (warp/examples/optim/example_fluid_checkpoint.py, kernels imported unmodified; 512x512 grid)."""
    ex = pytest.importorskip("warp.examples.optim.example_fluid_checkpoint")
    N, steps, jacobi, iters, dt, lr = int(ex.N_GRID), 2, 4, 3, 1.0, 2.0
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    target_np = (np.sin(xx / 40.0) * np.cos(yy / 55.0) > 0.3).astype(np.float32)

    def run(device):
        z = lambda: wp.zeros((N, N), dtype=float, device=device, requires_grad=True)  # noqa: E731
        vx, vy = [z() for _ in range(steps + 1)], [z() for _ in range(steps + 1)]
        wx, wy, div = [z() for _ in range(steps)], [z() for _ in range(steps)], [z() for _ in range(steps)]
        p = [z() for _ in range(steps * jacobi + 1)]
        rho = [z() for _ in range(steps + 1)]
        target = arr(target_np, float, device, False)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        wp.launch(ex.fill_initial_density, (N, N), inputs=[rho[0]], device=device)
        losses = []
        for _ in range(iters):
            loss.zero_()
            tape = wp.Tape()
            with tape:
                for t in range(1, steps + 1):
                    wp.launch(ex.advect, (N, N), inputs=[dt, vx[t - 1], vy[t - 1], vx[t - 1]], outputs=[wx[t - 1]],
                              device=device)
                    wp.launch(ex.advect, (N, N), inputs=[dt, vx[t - 1], vy[t - 1], vy[t - 1]], outputs=[wy[t - 1]],
                              device=device)
                    wp.launch(ex.divergence, (N, N), inputs=[wx[t - 1], wy[t - 1]], outputs=[div[t - 1]],
                              device=device)
                    for k in range(jacobi):
                        i0 = jacobi * (t - 1) + k
                        wp.launch(ex.jacobi_iter, (N, N), inputs=[div[t - 1], p[i0]], outputs=[p[i0 + 1]],
                                  device=device)
                    wp.launch(ex.update_velocities, (N, N), inputs=[p[jacobi * t], wx[t - 1], wy[t - 1]],
                              outputs=[vx[t], vy[t]], device=device)
                    wp.launch(ex.advect, (N, N), inputs=[dt, vx[t], vy[t], rho[t - 1]], outputs=[rho[t]],
                              device=device)
                wp.launch(ex.compute_loss, (N, N), inputs=[rho[steps], target], outputs=[loss], device=device)
            tape.backward(loss)
            losses.append(float(loss.numpy()[0]))
            for v in (vx[0], vy[0]):  # normalized gradient step on the initial velocity
                g = v.grad.numpy()
                v.numpy()[...] -= lr * g / max(float(np.abs(g).max()), 1e-30)
            tape.zero()
        return np.array(losses)

    lc, lm = both(run)
    assert lc[-1] < lc[0]  # the optimization makes progress
    np.testing.assert_allclose(lm, lc, rtol=1e-3)
