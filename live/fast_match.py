"""Conservative prefilter before the same OpenCV matcher, with an unfiltered fallback.

Use only on normalized 128-D RootSIFT. A bound on squared Euclidean distance excludes
queries that cannot pass the original ratio test. All remaining nearest-neighbour
decisions are still made by OpenCV, including the reverse direction. Uses g++ on
AVX-512F hosts, with no fast-math reassociation. Build only from reviewed sources.
"""
import ctypes as ct, os, tempfile, subprocess, sys, functools
from pathlib import Path
import numpy as np
from stream import cv,compare as reference
import resume_display as original

CPP=r"""
#include <immintrin.h>
#include <cmath>
#include <cstdint>
template<int N>
static inline __attribute__((always_inline))
void batch(const float* a, const float* b, __m512 &m0, __m512 &m1,
           __m512 &s0, __m512 &s1) {
    __m512 t0[N], t1[N];
    #pragma GCC unroll 16
    for(int j=0;j<N;++j){ t0[j]=t1[j]=_mm512_setzero_ps(); }
    for(int k=0;k<128;++k){
        __m512 u=_mm512_loadu_ps(a+k*32), v=_mm512_loadu_ps(a+k*32+16);
        #pragma GCC unroll 16
        for(int j=0;j<N;++j){
            __m512 w=_mm512_set1_ps(b[j*128+k]);
            t0[j]=_mm512_fmadd_ps(u,w,t0[j]);
            t1[j]=_mm512_fmadd_ps(v,w,t1[j]);
        }
    }
    #pragma GCC unroll 16
    for(int j=0;j<N;++j){
        s0=_mm512_max_ps(s0,_mm512_min_ps(t0[j],m0));
        s1=_mm512_max_ps(s1,_mm512_min_ps(t1[j],m1));
        m0=_mm512_max_ps(m0,t0[j]);
        m1=_mm512_max_ps(m1,t1[j]);
    }
}
extern "C" int shortlist(const float* a, const float* b, int n, int m, int* ids){
    int cnt=0;
    for (int i=0;i<n;i+=32,a+=4096) {
        __m512 first=_mm512_set1_ps(-2.f), second=first, next=first, sub=first;
        int j=0;
        for(;j+10<=m;j+=10) batch<10>(a,b+128*j,first,next,second,sub);
        for(;j<m;++j) batch<1>(a,b+128*j,first,next,second,sub);
        float f[32],s[32];
        _mm512_storeu_ps(f,first);_mm512_storeu_ps(f+16,next);
        _mm512_storeu_ps(s,second);_mm512_storeu_ps(s+16,sub);
        for(int k=0;k<32 && i+k<n;++k)
            if (1.0-double(f[k]) <= 0.6241*(1.0-double(s[k]))+0.00025)
                ids[cnt++]=i+k;
    }
    return cnt;
}
"""
_native=None
def build():
    global _native
    if _native is not None:return _native
    if 'avx512f' not in Path('/proc/cpuinfo').read_text():raise RuntimeError('use original routine on this CPU')
    with tempfile.TemporaryDirectory() as d:
        target=Path(d)/'screen.so'
        subprocess.run(['g++','-shared','-fPIC','-O3','-mavx512f','-mfma','-x','c++','-','-o',str(target)],input=CPP.encode(),check=True)
        lib=ct.CDLL(str(target))
    f=lib.shortlist;f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p];f.restype=ct.c_int
    _native=f;return f

def suitable(u):
    if u.ndim!=2 or u.shape[1]!=128 or len(u)<2 or u.dtype!=np.float32 or not u.flags.c_contiguous:return False
    z=np.einsum('ij,ij->i',u,u,dtype=np.float64)
    return bool(np.all(np.abs(z-1)<1.e-5) and u.min()>=0)
def pack(u):
    padded=np.zeros(((len(u)+31)//32*32,128),np.float32)
    padded[:len(u)]=u
    return np.ascontiguousarray(padded.reshape(-1,32,128).transpose(0,2,1))
def possible(p,n,v):
    ids=np.empty(n,np.int32)
    count=_native(p.ctypes.data,v.ctypes.data,n,len(v),ids.ctypes.data)
    return ids[:count]
def fast(a,b,p):
    if a is None or b is None:return (0,0,0,0)
    x,u,area=a;y,v,other=b
    if p is None:return reference(a,b)
    idx=possible(p,len(u),v)
    if len(idx)<6:return (0,0,0,0)
    m=cv.BFMatcher()
    forward=[(int(idx[z.queryIdx]),z.trainIdx) for z,w in m.knnMatch(u[idx],v,k=2) if z.distance<.79*w.distance]
    if len(forward)<6:return (0,0,0,0)
    sub=sorted({j for i,j in forward})
    rev={(z.trainIdx,sub[z.queryIdx]) for z,w in m.knnMatch(v[sub],u,k=2) if z.distance<.79*w.distance}
    n=len(rev.intersection(forward))
    if n<6:return 0,n,0,0
    return reference(a,b)
def prepare(a):
    return pack(a[1]) if a is not None and suitable(a[1]) else None
def compare(a,b):
    if a is None or b is None:return reference(a,b)
    if not suitable(b[1]):return reference(a,b)
    return fast(a,b,prepare(a))

def run(pdfs,root,jobs):
    build()
    # Preserve the original comparison, indexing, commit and resume code. Verify
    # target arrays once when loading. Cache just the current packed query.
    loader=original.get_regions
    def load(r):
        chips=loader(r)
        valid={id(t[2][1]) for t in chips if t[2] is not None and suitable(t[2][1])}
        prev=[None,None]
        def dispatch(a,b):
            if b is None or a is None or id(b[1]) not in valid:return reference(a,b)
            if a is not prev[0]:
                packed=prepare(a);prev[:]=[a,packed]
            return fast(a,b,prev[1])
        original.compare=dispatch
        return chips
    original.get_regions=load
    try:original.run(pdfs,root,jobs)
    finally:original.compare=reference;original.get_regions=loader
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
