/* SPDX-License-Identifier: MIT */
/* CPU contract/order fixture; fake device addresses never dereferenced. */
#include "lie/cuda_gdn.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static unsigned calls,fail_at,trace[5];static lie_cuda_span last_guard;
static lie_status step(unsigned id) { trace[calls++]=id;return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_gdn_device(const lie_cuda_gdn_args *a,lie_error *e) { (void)a;(void)e;return step(0); }
#define STEP(name,id) lie_status lie_cuda_gdn_##name(const lie_cuda_gdn_args *a,lie_cuda_span g,lie_error *e) { (void)a;(void)e;last_guard=g;return step(id); }
lie_status lie_cuda_gdn_decode(const lie_cuda_gdn_args *a,lie_cuda_span g,uint32_t sticky,lie_error *e) {
    (void)a;(void)e;(void)sticky;last_guard=g;return step(1);
}
const char *cudaGetErrorString(cudaError_t code) { (void)code;return "Unexpected CUDA call in host fixture"; }
cudaError_t cudaMemcpyAsync(void *d,const void *s,size_t n,int kind,cudaStream_t stream) {
    (void)d;(void)s;(void)n;(void)kind;(void)stream;assert(0);return cudaErrorUnknown;
}
lie_status lie_cuda_window_shift_serial_enqueue(const lie_cuda_window_shift_serial_args *a,lie_error *e) {
    (void)a;(void)e;assert(0);return LIE_BACKEND_FAILED;
}
 STEP(front,2) STEP(prefill,3) STEP(back,4) STEP(replay,5) STEP(tail,6)
static void spans(lie_cuda_gdn_args *a) {
    lie_cuda_gdn_sizes s;assert(lie_cuda_gdn_layout(a,&s,NULL)==LIE_OK);
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)
        a->buffers[i]=(lie_cuda_span){s.bytes[i]?(void*)((uintptr_t)(i+1)*0x1000000000ull):NULL,s.bytes[i]};
}
int main(void) {
    lie_cuda_gdn_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.nk=16,.nv=48,.epsilon=1e-6f,
        .launch={1,sizeof(lie_cuda_gdn_launch),48,0},.stream=(void*)1};
    lie_cuda_gdn_sizes s;lie_error e={0};
    for(unsigned convention=0;convention<=LIE_GDN_GGUF_TILED;++convention)
    for (unsigned mode=0;mode<3;++mode) {
        a.convention=convention;
        a.mode=mode;spans(&a);assert(lie_cuda_gdn_validate(&a,&s,&e)==LIE_OK);
        assert(s.channels==10240 && s.projection_width==16480 && s.bytes[LIE_GDN_STATE_IN]==3145728);
        unsigned prepared=mode==LIE_GDN_PREFILL;
#ifdef LIE_DS4_GDN_DECODE_CANDIDATE
        prepared|=mode==LIE_GDN_DECODE&&convention==LIE_GDN_GGUF_TILED;
#endif
        assert(s.bytes[LIE_GDN_Q]==(prepared?s.bytes[LIE_GDN_K]:0u));
        assert(s.bytes[LIE_GDN_Y]==(prepared?s.bytes[LIE_GDN_V]:0u));
        unsigned n=mode==1?5:3;calls=fail_at=0;assert(lie_cuda_gdn_enqueue(&a,&e)==LIE_OK && calls==n);
        assert(trace[0]==0 && trace[n-1]==6);
        if (mode==1) assert(trace[1]==2 && trace[2]==3 && trace[3]==4);else assert(trace[1]==(mode?5u:1u));
        for (unsigned k=1;k<=n;++k) { calls=0;fail_at=k;assert(lie_cuda_gdn_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==k); }
        lie_cuda_span guard={(void*)0x700000000000ull,4};calls=fail_at=0;
        assert(lie_cuda_gdn_guard_enqueue(&a,guard,&e)==LIE_OK && calls==n && last_guard.data==guard.data);
        for(unsigned k=1;k<=n;++k) { calls=0;fail_at=k;assert(lie_cuda_gdn_guard_enqueue(&a,guard,&e)==LIE_BACKEND_FAILED && calls==k); }
        for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) if(s.bytes[i]) {
            lie_cuda_span alias={a.buffers[i].data,4};calls=0;assert(lie_cuda_gdn_guard_enqueue(&a,alias,&e)==LIE_INVALID && !calls);
            alias.data=(char*)a.buffers[i].data+s.bytes[i]-4;assert(lie_cuda_gdn_guard_validate(&a,alias,&e)==LIE_INVALID);
        }
        calls=0;assert(lie_cuda_gdn_guard_enqueue(&a,(lie_cuda_span){0},&e)==LIE_INVALID && !calls);
        guard.bytes=3;assert(lie_cuda_gdn_guard_validate(&a,guard,&e)==LIE_INVALID);guard.bytes=4;guard.data=(void*)17;assert(lie_cuda_gdn_guard_validate(&a,guard,&e)==LIE_INVALID);
        for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
            lie_cuda_gdn_args b=a;
            if (s.bytes[i]) { --b.buffers[i].bytes;assert(lie_cuda_gdn_validate(&b,&s,&e)==LIE_INVALID); }
        }
        for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) for (unsigned j=0;j<i;++j)
            if (s.bytes[i] && s.bytes[j]) { lie_cuda_gdn_args b=a;b.buffers[i].data=b.buffers[j].data;
                calls=0;assert(lie_cuda_gdn_enqueue(&b,&e)==LIE_INVALID && !calls); }
    }
    a.rows=0;spans(&a);calls=fail_at=0;assert(lie_cuda_gdn_enqueue(&a,&e)==LIE_OK);
    assert(s.bytes[LIE_GDN_STATE_IN]>0);
    for (unsigned mode=0;mode<2;++mode) { lie_cuda_gdn_args b=a;b.mode=mode;assert(lie_cuda_gdn_layout(&b,&s,&e)==LIE_INVALID); }
    lie_cuda_gdn_args b=a;b.epsilon=NAN;assert(lie_cuda_gdn_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.convention=2;assert(lie_cuda_gdn_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.nk=8;assert(lie_cuda_gdn_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.rows=1048577;assert(lie_cuda_gdn_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.stream=NULL;assert(lie_cuda_gdn_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.buffers[LIE_GDN_STATE_IN].data=(void*)(UINTPTR_MAX-15);assert(lie_cuda_gdn_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.buffers[LIE_GDN_Q]=(lie_cuda_span){(void*)16,16};assert(lie_cuda_gdn_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.launch.device=-1;assert(lie_cuda_gdn_validate(&b,&s,&e)==LIE_INVALID);
    for(unsigned serial=0;serial<2;++serial) {
        a.mode=serial?LIE_GDN_REPLAY:LIE_GDN_DECODE;a.rows=7;spans(&a);
        a.buffers[LIE_GDN_CONV_OUT]=(lie_cuda_span){0};
        if(serial)a.buffers[LIE_GDN_CONV_IN]=a.buffers[LIE_GDN_PROJECTION]=(lie_cuda_span){0};
        assert(lie_cuda_gdn_serial_validate(&a,&s,&e)==LIE_OK && !s.bytes[LIE_GDN_CONV_OUT]);
        if(serial)assert(!s.bytes[LIE_GDN_CONV_IN] && !s.bytes[LIE_GDN_PROJECTION]);
        calls=fail_at=0;assert(lie_cuda_gdn_serial_enqueue(&a,&e)==LIE_OK && calls==2 && trace[0]==0 && trace[1]==(serial?5u:1u));
        lie_cuda_span guard={(void*)0x700000000000ull,4};calls=0;
        assert(lie_cuda_gdn_serial_guard_enqueue(&a,guard,&e)==LIE_OK && calls==2 && last_guard.data==guard.data);
        for(unsigned i=1;i<=2;++i) {calls=0;fail_at=i;assert(lie_cuda_gdn_serial_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==i);}
        calls=fail_at=0;assert(lie_cuda_gdn_serial_guard_enqueue(&a,(lie_cuda_span){a.buffers[LIE_GDN_STATE_IN].data,4},&e)==LIE_INVALID && !calls);
        lie_cuda_gdn_sizes before=s;b=a;b.buffers[LIE_GDN_CONV_OUT]=(lie_cuda_span){(void*)16,16};
        assert(lie_cuda_gdn_serial_validate(&b,&s,&e)==LIE_INVALID && !memcmp(&s,&before,sizeof(s)));
        b=a;b.stream=NULL;assert(lie_cuda_gdn_serial_validate(&b,&s,&e)==LIE_INVALID && !memcmp(&s,&before,sizeof(s)));
        assert(lie_cuda_gdn_serial_validate(&a,(lie_cuda_gdn_sizes *)&a,NULL)==LIE_INVALID);
        assert(lie_cuda_gdn_serial_validate(&a,(lie_cuda_gdn_sizes *)a.buffers[LIE_GDN_STATE_IN].data,NULL)==LIE_INVALID);
    }
    a.rows=0;
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)if(i!=LIE_GDN_STATE_IN && i!=LIE_GDN_STATE_OUT)a.buffers[i]=(lie_cuda_span){0};
    calls=fail_at=0;assert(lie_cuda_gdn_serial_enqueue(&a,&e)==LIE_OK && calls==2 && trace[1]==5);
    puts("DeltaNet C contracts and enqueue ordering: PASS (CPU ONLY)");return 0;
}
