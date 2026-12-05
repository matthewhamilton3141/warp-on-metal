#define WP_NO_BFLOAT16

#define WP_TILE_BLOCK_DIM 256
#define WP_NO_CRT
#include "builtin.h"
#include "deterministic.h"

// Map wp.breakpoint() to a device brkpt at the call site so cuda-gdb attributes the stop to the generated .cu line
#if defined(__CUDACC__) && !defined(_MSC_VER)
#define __debugbreak() __brkpt()
#endif

#define builtin_tid1d() wp::tid(_idx, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, _idx, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, _idx, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, _idx, dim)

#define builtin_block_dim() wp::block_dim()

// CUDA Thread Block Cluster shape declaration. Expands to __cluster_dims__
// only on devices that support clusters (compute capability 9.0+); otherwise
// expands to nothing so the same source compiles cleanly for any target arch.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define WP_CLUSTER_DIMS(x, y, z) __cluster_dims__(x, y, z)
#else
#define WP_CLUSTER_DIMS(x, y, z)
#endif

// Maximum registers per thread. __maxnreg__ was added in CUDA Toolkit 12.4;
// older toolkits ignore the opt-in so the same source remains compilable.
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
#define WP_MAXNREG(n) __maxnreg__(n)
#else
#define WP_MAXNREG(n)
#endif

// Allow PTXAS to spill registers into shared memory. CUDA Toolkit 13.0
// introduced the pragma, which is unavailable in device-debug compilation.
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13) && !defined(_DEBUG)
#define WP_ENABLE_SMEM_SPILLING() asm volatile(".pragma \"enable_smem_spilling\";");
#else
#define WP_ENABLE_SMEM_SPILLING()
#endif


// avoid namespacing of float type for casting to float type, this is to avoid wp::float(x), which is not valid in C++
#define float(x) cast_float(x)
#define adj_float(x, adj_x, adj_ret) adj_cast_float(x, adj_x, adj_ret)

#define int(x) cast_int(x)
#define adj_int(x, adj_x, adj_ret) adj_cast_int(x, adj_x, adj_ret)



extern "C" __global__ void integrate_a5d47a60_cuda_kernel_forward(
    wp::launch_bounds_t<1> dim,
    wp::array_t<wp::vec_t<3, wp::float32>> var_x,
    wp::array_t<wp::vec_t<3, wp::float32>> var_v,
    wp::vec_t<3, wp::float32> var_g,
    wp::float32 var_dt)
{
    

    const size_t _idx = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x * blockDim.x) + static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (_idx >= dim.size) return;
            // reset shared memory allocator
    

        //---------
        // primal vars
        wp::int32 var_0;
        wp::vec_t<3, wp::float32>* var_1;
        wp::vec_t<3, wp::float32> var_2;
        wp::vec_t<3, wp::float32> var_3;
        const wp::int32 var_4 = 1;
        wp::vec_t<3, wp::float32> var_5;
        wp::vec_t<3, wp::float32>* var_6;
        wp::vec_t<3, wp::float32>* var_7;
        wp::vec_t<3, wp::float32> var_8;
        const wp::int32 var_9 = 1;
        wp::vec_t<3, wp::float32> var_10;
        wp::vec_t<3, wp::float32> var_11;
        const wp::int32 var_12 = 1;
        wp::vec_t<3, wp::float32> var_13;
        wp::vec_t<3, wp::float32>* var_14;
        const wp::int32 var_15 = 1;
        wp::float32 var_16;
        const wp::int32 var_17 = 1;
        wp::vec_t<3, wp::float32> var_18;
        const wp::float32 var_19 = 0.0;
        bool var_20;
        wp::vec_t<3, wp::float32>* var_21;
        const wp::int32 var_22 = 0;
        wp::float32 var_23;
        const wp::int32 var_24 = 1;
        wp::vec_t<3, wp::float32> var_25;
        const wp::float32 var_26 = 0.0;
        wp::vec_t<3, wp::float32>* var_27;
        const wp::int32 var_28 = 2;
        wp::float32 var_29;
        const wp::int32 var_30 = 1;
        wp::vec_t<3, wp::float32> var_31;
        wp::vec_t<3, wp::float32> var_32;
        wp::vec_t<3, wp::float32>* var_33;
        const wp::int32 var_34 = 0;
        wp::float32 var_35;
        const wp::int32 var_36 = 1;
        wp::vec_t<3, wp::float32> var_37;
        const wp::float32 var_38 = -0.5;
        wp::vec_t<3, wp::float32>* var_39;
        const wp::int32 var_40 = 1;
        wp::float32 var_41;
        const wp::int32 var_42 = 1;
        wp::vec_t<3, wp::float32> var_43;
        wp::float32 var_44;
        wp::vec_t<3, wp::float32>* var_45;
        const wp::int32 var_46 = 2;
        wp::float32 var_47;
        const wp::int32 var_48 = 1;
        wp::vec_t<3, wp::float32> var_49;
        wp::vec_t<3, wp::float32> var_50;
        //---------
        // forward
        // def integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), g: wp.vec3, dt: float):       <L 10>
        // i = wp.tid()                                                                           <L 11>
        var_0 = builtin_tid1d();
        // v[i] = v[i] + g * dt                                                                   <L 12>
        var_1 = wp::address(var_v, var_0);
        var_2 = wp::mul(var_g, var_dt);
        var_5 = wp::load(var_1, var_v, var_4);
        var_3 = wp::add(var_5, var_2);
        wp::array_store(var_v, var_0, var_3);
        // x[i] = x[i] + v[i] * dt                                                                <L 13>
        var_6 = wp::address(var_x, var_0);
        var_7 = wp::address(var_v, var_0);
        var_10 = wp::load(var_7, var_v, var_9);
        var_8 = wp::mul(var_10, var_dt);
        var_13 = wp::load(var_6, var_x, var_12);
        var_11 = wp::add(var_13, var_8);
        wp::array_store(var_x, var_0, var_11);
        // if x[i][1] < 0.0:                                                                      <L 14>
        var_14 = wp::address(var_x, var_0);
        var_18 = wp::load(var_14, var_x, var_17);
        var_16 = wp::extract(var_18, var_15);
        var_20 = (var_16 < var_19);
        if (var_20) {
            // x[i] = wp.vec3(x[i][0], 0.0, x[i][2])                                              <L 15>
            var_21 = wp::address(var_x, var_0);
            var_25 = wp::load(var_21, var_x, var_24);
            var_23 = wp::extract(var_25, var_22);
            var_27 = wp::address(var_x, var_0);
            var_31 = wp::load(var_27, var_x, var_30);
            var_29 = wp::extract(var_31, var_28);
            var_32 = wp::vec_t<3, wp::float32>(var_23, var_26, var_29);
            wp::array_store(var_x, var_0, var_32);
            // v[i] = wp.vec3(v[i][0], -0.5 * v[i][1], v[i][2])                                   <L 16>
            var_33 = wp::address(var_v, var_0);
            var_37 = wp::load(var_33, var_v, var_36);
            var_35 = wp::extract(var_37, var_34);
            var_39 = wp::address(var_v, var_0);
            var_43 = wp::load(var_39, var_v, var_42);
            var_41 = wp::extract(var_43, var_40);
            var_44 = wp::mul(var_38, var_41);
            var_45 = wp::address(var_v, var_0);
            var_49 = wp::load(var_45, var_v, var_48);
            var_47 = wp::extract(var_49, var_46);
            var_50 = wp::vec_t<3, wp::float32>(var_35, var_44, var_47);
            wp::array_store(var_v, var_0, var_50);
        }
}

