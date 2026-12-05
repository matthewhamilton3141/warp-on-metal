import sys; sys.path.insert(0, "spike")
import mtl
tests = {
"unqualified ptr local": "void f(){ float a=1; float* p=&a; *p=2; }",
"unqualified ref param": "void g(float& r){ r=1; } kernel void k(uint i [[thread_position_in_grid]]){ float a; g(a); }",
"template + operator": "template<int N,typename T> struct v{T c[N]; v operator+(v o) const {v r; for(int i=0;i<N;i++) r.c[i]=c[i]+o.c[i]; return r;}}; kernel void k(){ v<3,float> a,b; a=a+b; }",
"device ptr in struct": "struct A{ device float* data; int n; }; kernel void k(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]){ if((int)i<a.n) a.data[i]+=1; }",
"size_t / uint64": "kernel void k(device ulong* o [[buffer(0)]], uint i [[thread_position_in_grid]]){ size_t x = i; o[i]=x*3; }",
"static func + namespace": "namespace wp { static inline float add(float a, float b){return a+b;} } kernel void k(device float* o [[buffer(0)]]){ o[0]=wp::add(1,2); }",
}
for name, src in tests.items():
    try: mtl.compile("#include <metal_stdlib>\nusing namespace metal;\n"+src); print("OK  ", name)
    except Exception as e: print("FAIL", name, "->", str(e).splitlines()[-1][:200] if str(e) else e)
