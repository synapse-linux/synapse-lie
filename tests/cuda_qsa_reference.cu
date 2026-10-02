// SPDX-License-Identifier: MIT
// Independent scalar GPU heap selection; no radix cut or parallel rank scan.
#include "lie/cuda_qsa.h"
#include <cuda_runtime.h>
#include <cmath>
namespace {
struct Entry { float score;unsigned id; };
__device__ bool better(Entry a,Entry b) {
    if (a.score>b.score) return true;if (a.score<b.score) return false;
    if (a.score==0 && b.score==0 && signbit(a.score)!=signbit(b.score)) return !signbit(a.score);
    return a.id<b.id;
}
__global__ void reference(lie_cuda_qsa_select_args a,Entry *heap) {
    unsigned r=blockIdx.x;if (threadIdx.x) return;unsigned long long pos=*(const unsigned*)a.position.data,end=pos+r+1;
    int *counts=(int*)a.counts.data,*sparse=(int*)a.sparse.data,*ids=(int*)a.ids.data+(size_t)r*(a.budget+a.ratio);
    unsigned *status=(unsigned*)a.status.data;counts[r]=sparse[r]=0;status[r]=0;
    if (pos+a.rows>a.context) { status[r]=LIE_QSA_POSITION_FAULT;return; }
    unsigned complete=(unsigned)end/a.ratio,top=a.budget/a.ratio;
    if (complete<=top) { counts[r]=(int)end;return; }
    heap+=(size_t)r*top;unsigned size=0;const float *scores=(const float*)a.scores.data+(size_t)r*((a.capacity+a.ratio-1)/a.ratio);
    for (unsigned b=0;b<complete;++b) {
        Entry value={scores[b],b};if (!isfinite(value.score)) { status[r]=LIE_QSA_SCORE_FAULT;return; }
        if (size<top) {
            unsigned at=size++;heap[at]=value;
            while (at) { unsigned parent=(at-1)/2;if (!better(heap[parent],value)) break;heap[at]=heap[parent];at=parent;heap[at]=value; }
        } else if (better(value,heap[0])) {
            unsigned at=0;
            for (;;) {
                unsigned child=at*2+1;if (child>=size) break;
                if (child+1<size && better(heap[child],heap[child+1])) ++child;
                if (!better(value,heap[child])) break;heap[at]=heap[child];at=child;
            }
            heap[at]=value;
        }
    }
    /* Only top entries remain; insertion order by ID is independent of scores. */
    for (unsigned i=1;i<top;++i) { Entry v=heap[i];unsigned j=i;while (j && heap[j-1].id>v.id) { heap[j]=heap[j-1];--j; }heap[j]=v; }
    for (unsigned i=0;i<top;++i) for (unsigned t=0;t<a.ratio;++t) ids[i*a.ratio+t]=(int)(heap[i].id*a.ratio+t);
    for (unsigned t=complete*a.ratio;t<end;++t) ids[a.budget+t-complete*a.ratio]=(int)t;
    counts[r]=(int)(a.budget+end-complete*a.ratio);sparse[r]=1;
}
__global__ void fill(float *scores,unsigned rows,unsigned stride,unsigned pattern) {
    size_t at=(size_t)blockIdx.x*256+threadIdx.x;if (at>=(size_t)rows*stride) return;
    unsigned b=(unsigned)(at%stride),r=(unsigned)(at/stride),h=(b*1664525u+1013904223u)^(r*2654435761u);
    float v=0;
    if (pattern==0) v=(float)((int)(h%65536)-32768)/64;
    else if (pattern==1) v=7;
    else if (pattern==2) v=__uint_as_float((b&1)?0x80000000u:0);
    else if (pattern==3) v=(float)b;
    else v=(float)((b+r)%37);
    scores[at]=v;
}
}
extern "C" cudaError_t lie_test_qsa_reference(const lie_cuda_qsa_select_args *a,void *heap) {
    reference<<<a->rows,1,0,(cudaStream_t)a->stream>>>(*a,(Entry*)heap);return cudaGetLastError();
}
extern "C" cudaError_t lie_test_qsa_fill(void *scores,unsigned rows,unsigned stride,unsigned pattern,cudaStream_t stream) {
    fill<<<((size_t)rows*stride+255)/256,256,0,stream>>>((float*)scores,rows,stride,pattern);return cudaGetLastError();
}
