"""Print the CUDA C++ that Warp generates for a kernel, on a Mac with no CUDA."""
import sys
import warp as wp
from warp._src.context import ModuleBuilder

wp.config.quiet = True
wp.init()

@wp.kernel
def integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), g: wp.vec3, dt: float):
    i = wp.tid()
    v[i] = v[i] + g * dt
    x[i] = x[i] + v[i] * dt
    if x[i][1] < 0.0:
        x[i] = wp.vec3(x[i][0], 0.0, x[i][2])
        v[i] = wp.vec3(v[i][0], -0.5 * v[i][1], v[i][2])

mod = integrate.module
opts = dict(mod.options)
opts["enable_backward"] = False
b = ModuleBuilder(mod, opts, target="cuda")
src = b.codegen("cuda")
open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout", "w").write(src)
