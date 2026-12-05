# A CUDA-style block reduction ported to MSL, run through torch.mps.compile_shader.
import torch, time
src = r'''
#include <metal_stdlib>
using namespace metal;
// CUDA: __global__ void block_sum(const float* x, float* out, uint n)
kernel void block_sum(device const float* x      [[buffer(0)]],
                      device atomic_float* out    [[buffer(1)]],
                      constant uint& n            [[buffer(2)]],
                      uint gid  [[thread_position_in_grid]],        // blockIdx.x*blockDim.x+threadIdx.x
                      uint lid  [[thread_position_in_threadgroup]], // threadIdx.x
                      uint lane [[thread_index_in_simdgroup]],      // threadIdx.x % 32
                      uint sg   [[simdgroup_index_in_threadgroup]], // threadIdx.x / 32
                      uint nsg  [[simdgroups_per_threadgroup]]) {
  threadgroup float partial[32];                  // __shared__ float partial[32];
  float v = gid < n ? x[gid] : 0.0f;
  v = simd_sum(v);                                // replaces a __shfl_down_sync loop
  if (lane == 0) partial[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);// __syncthreads()
  if (sg == 0) {
    v = lane < nsg ? partial[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0) atomic_fetch_add_explicit(out, v, memory_order_relaxed); // atomicAdd
  }
}
'''
lib = torch.mps.compile_shader(src)
for n in (1, 1000, 1 << 20, (1 << 24) + 7):
    x = torch.rand(n, device="mps")
    out = torch.zeros(1, device="mps")
    lib.block_sum(x, out, n, threads=n, group_size=256)
    ref = x.cpu().double().sum().item()
    torch.mps.synchronize()
    print(f"n={n:>9}  metal={out.item():.6g}  torch={ref:.6g}  relerr={abs(out.item()-ref)/max(ref,1e-9):.1e}")
try:
    torch.mps.compile_shader("kernel void d(device double* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = 1.0; }")
    print("fp64 kernel compiled")
except Exception as e:
    print("fp64 kernel rejected:", str(e).splitlines()[0][:160])
