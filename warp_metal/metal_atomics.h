// Metal atomics for Warp's scalar atomic API. Non-template overloads beat Warp's generic
// templates (whose non-CUDA branch is a plain, racy `+=`). Vector/matrix atomics in vec.h and
// mat.h call these per component. All relaxed, like Warp's CUDA path.
#define WPM_A(T, p) ((device metal::atomic<T>*)(p))
#define WPM_RELAXED metal::memory_order_relaxed

namespace wp {

inline float  atomic_add(float device* p, float v)  { return metal::atomic_fetch_add_explicit(WPM_A(float, p), v, WPM_RELAXED); }
inline int    atomic_add(int device* p, int v)      { return metal::atomic_fetch_add_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint   atomic_add(uint device* p, uint v)    { return metal::atomic_fetch_add_explicit(WPM_A(uint, p), v, WPM_RELAXED); }
inline float  atomic_sub(float device* p, float v)  { return metal::atomic_fetch_sub_explicit(WPM_A(float, p), v, WPM_RELAXED); }
inline int    atomic_sub(int device* p, int v)      { return metal::atomic_fetch_sub_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint   atomic_sub(uint device* p, uint v)    { return metal::atomic_fetch_sub_explicit(WPM_A(uint, p), v, WPM_RELAXED); }

inline int    atomic_min(int device* p, int v)      { return metal::atomic_fetch_min_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint   atomic_min(uint device* p, uint v)    { return metal::atomic_fetch_min_explicit(WPM_A(uint, p), v, WPM_RELAXED); }
inline int    atomic_max(int device* p, int v)      { return metal::atomic_fetch_max_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint   atomic_max(uint device* p, uint v)    { return metal::atomic_fetch_max_explicit(WPM_A(uint, p), v, WPM_RELAXED); }

// float min/max: compare-and-swap loop on the float itself
inline float atomic_min(float device* p, float v) {
    device metal::atomic<float>* a = WPM_A(float, p);
    float old = metal::atomic_load_explicit(a, WPM_RELAXED);
    while (v < old && !metal::atomic_compare_exchange_weak_explicit(a, &old, v, WPM_RELAXED, WPM_RELAXED)) {}
    return old;
}
inline float atomic_max(float device* p, float v) {
    device metal::atomic<float>* a = WPM_A(float, p);
    float old = metal::atomic_load_explicit(a, WPM_RELAXED);
    while (v > old && !metal::atomic_compare_exchange_weak_explicit(a, &old, v, WPM_RELAXED, WPM_RELAXED)) {}
    return old;
}

inline float atomic_exch(float device* p, float v)  { return metal::atomic_exchange_explicit(WPM_A(float, p), v, WPM_RELAXED); }
inline int   atomic_exch(int device* p, int v)      { return metal::atomic_exchange_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint  atomic_exch(uint device* p, uint v)    { return metal::atomic_exchange_explicit(WPM_A(uint, p), v, WPM_RELAXED); }
inline int   atomic_cas(int device* p, int c, int v) {
    metal::atomic_compare_exchange_weak_explicit(WPM_A(int, p), &c, v, WPM_RELAXED, WPM_RELAXED); return c; }
inline uint  atomic_cas(uint device* p, uint c, uint v) {
    metal::atomic_compare_exchange_weak_explicit(WPM_A(uint, p), &c, v, WPM_RELAXED, WPM_RELAXED); return c; }
inline float atomic_cas(float device* p, float c, float v) {
    metal::atomic_compare_exchange_weak_explicit(WPM_A(float, p), &c, v, WPM_RELAXED, WPM_RELAXED); return c; }

inline int   atomic_and(int device* p, int v)   { return metal::atomic_fetch_and_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint  atomic_and(uint device* p, uint v) { return metal::atomic_fetch_and_explicit(WPM_A(uint, p), v, WPM_RELAXED); }
inline int   atomic_or(int device* p, int v)    { return metal::atomic_fetch_or_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint  atomic_or(uint device* p, uint v)  { return metal::atomic_fetch_or_explicit(WPM_A(uint, p), v, WPM_RELAXED); }
inline int   atomic_xor(int device* p, int v)   { return metal::atomic_fetch_xor_explicit(WPM_A(int, p), v, WPM_RELAXED); }
inline uint  atomic_xor(uint device* p, uint v) { return metal::atomic_fetch_xor_explicit(WPM_A(uint, p), v, WPM_RELAXED); }

}  // namespace wp
