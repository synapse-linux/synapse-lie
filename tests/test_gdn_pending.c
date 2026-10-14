/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_gdn_pending.h"
#include <assert.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static lie_cuda_span conv[3][36],rec[3][36];
static lie_cuda_gdn_pending_state states[3];
static lie_cuda_span span(const void *p,size_t bytes) {return (lie_cuda_span){(void *)p,bytes};}
static void init(unsigned nv) {
    for(unsigned i=0;i<3;++i) {
        states[i]=(lie_cuda_gdn_pending_state){11u*(i+1u),span(conv[i],sizeof(conv[i])),span(rec[i],sizeof(rec[i]))};
        for(unsigned li=0;li<36;++li) {
            uintptr_t base=UINT64_C(0x100000000)+(uint64_t)i*UINT64_C(0x100000000)+li*UINT64_C(0x4000000);
            conv[i][li]=(lie_cuda_span){(void *)base,3u*(2u*(nv/3u)+nv)*128u*2u};
            rec[i][li]=(lie_cuda_span){(void *)(base+UINT64_C(0x2000000)),(uint64_t)nv*128u*128u*4u};
        }
    }
}
static void finish(lie_pending_rows *p,lie_pending_rows_ticket t) {
    for(unsigned li=0;li<36;++li)assert(lie_pending_rows_attempt(p,t,li,NULL)==LIE_OK);
    assert(lie_pending_rows_seal(p,t,NULL)==LIE_OK);
    assert(lie_pending_rows_complete(p,t,LIE_PENDING_EXECUTED,NULL)==LIE_OK);
}
typedef struct {lie_pending_rows *core;lie_cuda_gdn_pending *binding;lie_pending_rows_ticket ticket;} foreign_args;
static void *foreign(void *arg) {
    foreign_args *a=arg;lie_cuda_gdn_pending_view view;
    lie_pending_rows_options opts;
    assert(lie_pending_rows_configuration(a->core,&opts,NULL)==LIE_WRONG_OWNER);
    assert(lie_cuda_gdn_pending_bind(a->binding,a->ticket,span(states,sizeof(states)),&view,NULL)==LIE_WRONG_OWNER);
    lie_cuda_gdn_pending *copy=a->binding;
    assert(lie_cuda_gdn_pending_close(&copy,NULL)==LIE_WRONG_OWNER && copy==a->binding);
    return NULL;
}
int main(void) {
    unsigned refused=0;
    for(unsigned nv=24;nv<=48;nv+=24) {
        lie_pending_rows_options opts={3,2048,36,SIZE_MAX};lie_pending_rows *core=NULL;
        assert(lie_pending_rows_create(&opts,&core,NULL)==LIE_OK);
        for(unsigned i=0;i<3;++i)assert(lie_pending_rows_add(core,11u*(i+1u),NULL)==LIE_OK);
        size_t bytes=0;assert(lie_cuda_gdn_pending_plan(&opts,nv/3u,nv,&bytes,NULL)==LIE_OK);
        lie_cuda_gdn_pending *binding=NULL;
        assert(lie_cuda_gdn_pending_create(core,nv/3u,nv,bytes-1,&binding,NULL)==LIE_RESOURCE_LIMIT && !binding);
        assert(lie_cuda_gdn_pending_create(core,nv/3u,nv,bytes,&binding,NULL)==LIE_OK);
        lie_pending_rows_status snapshot;assert(lie_pending_rows_snapshot(core,&snapshot,NULL)==LIE_OK && snapshot.holds==1);
        assert(lie_pending_rows_close(&core,NULL)==LIE_INVALID && core);
        lie_pending_rows_input input[]={{11,2},{22,3},{33,1}};lie_pending_rows_ticket ticket;
        assert(lie_pending_rows_begin(core,input,3,&ticket,NULL)==LIE_OK);init(nv);
        foreign_args foreign_input={core,binding,ticket};pthread_t thread;
        assert(!pthread_create(&thread,NULL,foreign,&foreign_input));assert(!pthread_join(thread,NULL));
        lie_cuda_gdn_pending_view view,sentinel;
        memset(&sentinel,0xa5,sizeof(sentinel));memcpy(&view,&sentinel,sizeof(view));
#define REFUSE(call) do { assert((call)==LIE_INVALID);assert(!memcmp(&view,&sentinel,sizeof(view)));++refused;} while(0)
        REFUSE(lie_cuda_gdn_pending_bind(NULL,ticket,span(states,sizeof(states)),&view,NULL));
        lie_pending_rows_ticket stale={core,ticket.generation+1};
        REFUSE(lie_cuda_gdn_pending_bind(binding,stale,span(states,sizeof(states)),&view,NULL));
        states[1].id=11;REFUSE(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL));states[1].id=22;
        states[1].id=99;REFUSE(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL));states[1].id=22;
        REFUSE(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)-1),&view,NULL));
        states[2].recurrent.bytes--;REFUSE(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL));states[2].recurrent.bytes++;
        rec[2][35].bytes--;REFUSE(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL));rec[2][35].bytes++;
        lie_cuda_span saved=rec[2][35];rec[2][35].data=(void *)(uintptr_t)UINTPTR_MAX;
        REFUSE(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL));rec[2][35]=saved;
        assert(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL)==LIE_OK);
        assert(view.info.rows==6 && view.info.streams==3 && view.info.layers==36 && !view.info.current_parity && !view.info.folds);
        const int32_t *ints=view.integers.data;const int64_t *ptrs=view.pointers.data;
        assert(ints[view.info.starts]==0 && ints[view.info.starts+1]==2 && ints[view.info.starts+2]==5 && ints[view.info.starts+3]==6);
        for(unsigned li=0;li<36;++li)for(unsigned i=0;i<3;++i) {
            uint64_t at=3u*li+i;
            assert(ptrs[view.info.conv+at]==(int64_t)(uintptr_t)conv[i][li].data);
            assert(ptrs[view.info.state+at]==(int64_t)(uintptr_t)rec[i][li].data);
            assert(((const lie_cuda_span *)view.convolution.data)[at].data==conv[i][li].data);
            assert(((const lie_cuda_span *)view.recurrent.data)[at].data==rec[i][li].data);
        }
        const lie_cuda_gdn_segment *segments=view.args->segments.data;
        assert(((const lie_cuda_span *)segments[2].state_loans.data)[35].data==saved.data);
        memset(states,0,sizeof(states)); /* Caller descriptors are copied. */
        assert(((const lie_cuda_span *)segments[2].state_loans.data)[35].data==saved.data);
        lie_cuda_gdn_pending_view copy;memcpy(&copy,&view,sizeof(copy));
        assert(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL)==LIE_INVALID && !memcmp(&view,&copy,sizeof(view)));
        assert(lie_cuda_gdn_pending_close(&binding,NULL)==LIE_INVALID && binding);
        finish(core,ticket);assert(lie_cuda_gdn_pending_close(&binding,NULL)==LIE_INVALID && binding);
        int32_t kept[]={1,2,0};assert(lie_pending_rows_accept(core,ticket,kept,3,NULL)==LIE_OK);
        lie_pending_rows_input next[]={{33,2},{11,4},{22,1}};
        assert(lie_pending_rows_begin(core,next,3,&ticket,NULL)==LIE_OK);init(nv);
        lie_cuda_gdn_pending_state temp=states[0];states[0]=states[2];states[2]=temp;
        assert(lie_cuda_gdn_pending_bind(binding,ticket,span(states,sizeof(states)),&view,NULL)==LIE_OK);
        ints=view.integers.data;assert(view.info.current_parity==1 && view.info.folds && view.info.width==2);
        assert(ints[view.info.counts]==0 && ints[view.info.counts+1]==1 && ints[view.info.counts+2]==2);
        assert(ints[view.info.held]==0 && ints[view.info.held+1]==0);
        assert(ints[view.info.held+2]==0 && ints[view.info.held+3]==0);
        assert(ints[view.info.held+4]==2 && ints[view.info.held+5]==3);
        assert(view.args->saved_nodes==6 && view.args->current_parity==1);
        assert(((const lie_cuda_span *)view.recurrent.data)[1].data==rec[0][0].data);
        /* No premature close even after host cancellation. Partial fold poison
         * is simulated metadata, not a real GPU fault or rollback proof. */
        assert(lie_pending_rows_attempt(core,ticket,0,NULL)==LIE_OK);
        assert(lie_pending_rows_cancel(core,ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_pending_close(&binding,NULL)==LIE_INVALID && binding);
        assert(lie_pending_rows_seal(core,ticket,NULL)==LIE_OK);
        assert(lie_pending_rows_complete(core,ticket,LIE_PENDING_UNCERTAIN,NULL)==LIE_BACKEND_FAILED);
        assert(lie_pending_rows_close(&core,NULL)==LIE_INVALID && core);
        assert(lie_cuda_gdn_pending_close(&binding,NULL)==LIE_OK && !binding);
        assert(lie_pending_rows_close(&core,NULL)==LIE_OK && !core);
#undef REFUSE
    }
    printf("CPU GDN pending bridge: two geometries, retained stable-ID/prefix tables, selected layer pointers and %u unchanged-output refusals; no inference\n",refused);
    return 0;
}
