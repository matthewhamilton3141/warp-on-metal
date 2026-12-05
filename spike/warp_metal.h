// Minimal Metal Shading Language stand-in for Warp's builtin.h.
// Spike scope: forward-only, the builtins used by spike kernels.
// Layouts must match Warp's host-side ctypes structs exactly.
#include <metal_stdlib>
using namespace metal;

#define WP_ARRAY_MAX_DIMS 4

namespace wp {

typedef float float32;
typedef int int32;
typedef uint uint32;

template <int N, typename T> struct vec_t {
    T c[N];
    vec_t() { for (int i = 0; i < N; ++i) c[i] = T(0); }
    vec_t(T x, T y) { static_assert(N == 2, ""); c[0] = x; c[1] = y; }
    vec_t(T x, T y, T z) { static_assert(N == 3, ""); c[0] = x; c[1] = y; c[2] = z; }
    vec_t(T x, T y, T z, T w) { static_assert(N == 4, ""); c[0] = x; c[1] = y; c[2] = z; c[3] = w; }
};

template <int N, typename T> inline vec_t<N, T> add(vec_t<N, T> a, vec_t<N, T> b) {
    vec_t<N, T> r; for (int i = 0; i < N; ++i) r.c[i] = a.c[i] + b.c[i]; return r;
}
template <int N, typename T> inline vec_t<N, T> sub(vec_t<N, T> a, vec_t<N, T> b) {
    vec_t<N, T> r; for (int i = 0; i < N; ++i) r.c[i] = a.c[i] - b.c[i]; return r;
}
template <int N, typename T> inline vec_t<N, T> mul(vec_t<N, T> a, T s) {
    vec_t<N, T> r; for (int i = 0; i < N; ++i) r.c[i] = a.c[i] * s; return r;
}
template <int N, typename T> inline vec_t<N, T> mul(T s, vec_t<N, T> a) { return mul(a, s); }
template <int N, typename T> inline T extract(vec_t<N, T> a, int i) { return a.c[i]; }

inline float add(float a, float b) { return a + b; }
inline float sub(float a, float b) { return a - b; }
inline float mul(float a, float b) { return a * b; }
inline int add(int a, int b) { return a + b; }
inline int mul(int a, int b) { return a * b; }

// ---- arrays: same layout as warp.types.array_t (ctypes) ----
struct shape_t { int dims[WP_ARRAY_MAX_DIMS]; };

template <typename T> struct array_t {
    device T* data;
    device T* grad;
    shape_t shape;
    int strides[WP_ARRAY_MAX_DIMS];
    ushort ndim;
    ushort flags;
};

template <typename T> inline device T* address(thread const array_t<T>& a, int i) {
    return (device T*)((device char*)a.data + (long)i * a.strides[0]);
}
template <typename T> inline device T* address(thread const array_t<T>& a, int i, int j) {
    return (device T*)((device char*)a.data + (long)i * a.strides[0] + (long)j * a.strides[1]);
}
template <typename T, typename A> inline T load(device T* p, thread const A&, int) { return *p; }
template <typename T> inline T load(device T* p) { return *p; }
template <typename T> inline void array_store(thread const array_t<T>& a, int i, T v) { *address(a, i) = v; }
template <typename T> inline void array_store(thread const array_t<T>& a, int i, int j, T v) { *address(a, i, j) = v; }

// ---- launch bounds: same layout as warp's launch_bounds_t ctypes ----
template <int N> struct launch_bounds_t {
    uint shape[N];
    size_t size;
    size_t coord_mult;
};

template <int N> inline int tid(size_t index, thread const launch_bounds_t<N>& b) {
    if (b.coord_mult > 1) index /= b.coord_mult;
    if (N == 1) return int(index);
    size_t lin = index;
    for (int d = N - 1; d > 0; --d) lin /= b.shape[d];
    return int(lin);
}
template <int N> inline void tid(thread int& i, thread int& j, size_t index, thread const launch_bounds_t<N>& b) {
    if (b.coord_mult > 1) index /= b.coord_mult;
    j = int(index % b.shape[1]);
    i = int(index / b.shape[1]);
}

} // namespace wp

inline float cast_float(float x) { return x; }
inline float cast_float(int x) { return float(x); }
inline int cast_int(float x) { return int(x); }
inline int cast_int(int x) { return x; }
