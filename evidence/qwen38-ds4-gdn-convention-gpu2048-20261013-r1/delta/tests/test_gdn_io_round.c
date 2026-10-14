/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_gdn_round.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static lie_cuda_span conv[8], recurrent[8];
static unsigned calls, fail_at, guarded_calls, stages[3];
static lie_cuda_span seen_guards[3];
static lie_cuda_span memory(unsigned bank, unsigned i, uint64_t bytes) {
    return (lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x100000000) +
        (uint64_t)bank * UINT64_C(0x100000000) + (uint64_t)i * UINT64_C(0x4000000)),bytes};
}
static lie_status submit(unsigned stage, lie_cuda_span guard) {
    assert(calls < 3u); stages[calls] = stage; seen_guards[calls] = guard;
    if (guard.data) ++guarded_calls;
    return calls++ == fail_at ? LIE_BACKEND_FAILED : LIE_OK;
}
/* Metadata/submission-order fixture only. These stubs perform no model math. */
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *a, lie_error *e) {
    (void)e; return submit(a->kind == LIE_GDN_IO_FRONT ? 0u : 2u,(lie_cuda_span){0});
}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a, lie_cuda_span g, lie_error *e) {
    (void)e; return submit(a->kind == LIE_GDN_IO_FRONT ? 0u : 2u,g);
}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *a, lie_error *e) {
    (void)a; (void)e; return submit(1u,(lie_cuda_span){0});
}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *a, lie_cuda_span g, lie_error *e) {
    (void)a; (void)e; return submit(1u,g);
}
static lie_cuda_gdn_round_args fixture(unsigned nv, unsigned rows, unsigned streams, int pending) {
    lie_cuda_gdn_round_args a = {0};
    a.abi_version=LIE_CUDA_GDN_ROUND_ABI; a.struct_bytes=sizeof(a);
    lie_cuda_gdn_tree_launch launch={LIE_CUDA_GDN_TREE_ABI,sizeof(launch),0,INT32_MAX,65535,65535,65536};
    a.front=(lie_cuda_gdn_io_args){.abi_version=LIE_CUDA_GDN_IO_ABI,.struct_bytes=sizeof(a.front),
        .kind=LIE_GDN_IO_FRONT,.rows=rows,.streams=streams,.nk=nv/3u,.nv=nv,.launch=launch,.stream=(void *)1};
    a.back=(lie_cuda_gdn_io_args){.abi_version=LIE_CUDA_GDN_IO_ABI,.struct_bytes=sizeof(a.back),
        .kind=LIE_GDN_IO_BACK,.rows=rows,.nk=nv/3u,.nv=nv,.epsilon=1e-6f,.launch=launch,.stream=(void *)1};
    a.tree=(lie_cuda_gdn_tree_args){.abi_version=LIE_CUDA_GDN_TREE_ABI,.struct_bytes=sizeof(a.tree),
        .nodes=rows,.streams=streams,.max_rows=rows,.hk=nv/3u,.hv=nv,.dv=128,.key_type=LIE_GDN_TREE_F32,
        .table_mode=1,.launch=launch,.stream=(void *)1};
    if(pending){a.tree.pending_nodes=3;a.tree.pending_width=2;a.tree.pending_row_stride=2;a.tree.pending_count_stride=1;}
    lie_cuda_gdn_io_sizes f,b; lie_cuda_gdn_tree_sizes t;
    assert(lie_cuda_gdn_io_layout(&a.front,&f,NULL)==LIE_OK);
    assert(lie_cuda_gdn_io_layout(&a.back,&b,NULL)==LIE_OK);
    assert(lie_cuda_gdn_tree_layout(&a.tree,&t,NULL)==LIE_OK);
    for(unsigned i=0;i<LIE_GDN_IO_BUFFER_COUNT;++i){
        if(f.bytes[i])a.front.buffers[i]=memory(0,i,f.bytes[i]);
        if(b.bytes[i])a.back.buffers[i]=memory(2,i,b.bytes[i]);
    }
    for(unsigned i=0;i<LIE_GDN_TREE_BUFFER_COUNT;++i)
        if(t.bytes[i])a.tree.buffers[i]=memory(1,i,t.bytes[i]);
    for(unsigned i=0;i<5u;++i)a.tree.buffers[LIE_GDN_TREE_Q+i]=a.front.buffers[LIE_GDN_IO_Q+i];
    a.back.buffers[LIE_GDN_IO_P]=a.front.buffers[LIE_GDN_IO_P];
    a.back.buffers[LIE_GDN_IO_Y]=a.tree.buffers[LIE_GDN_TREE_Y];
    for(unsigned i=0;i<streams;++i){conv[i]=memory(3,i,f.conv_bytes);recurrent[i]=memory(4,i,t.state_bytes);}
    a.front.conv_loans=(lie_cuda_span){conv,streams*sizeof(*conv)};
    a.tree.state_loans=(lie_cuda_span){recurrent,streams*sizeof(*recurrent)};
    return a;
}
static void reset(unsigned fail){calls=guarded_calls=0;fail_at=fail;memset(stages,0xff,sizeof(stages));}
static void refuse(lie_cuda_gdn_round_args a) {
    reset(UINT_MAX); lie_error e={0}; assert(lie_cuda_gdn_round_enqueue(&a,&e)==LIE_INVALID);
    assert(calls==0 && e.message[0]);
}
int main(void) {
    const unsigned rows[]={1,2,33,2048}; unsigned good=0, refusals=0;
    for(unsigned nv=24;nv<=48;nv+=24)for(unsigned k=0;k<4;++k)for(unsigned streams=1;streams<=3;streams+=2)
        for(unsigned pending=0;pending<2;++pending){
            lie_cuda_gdn_round_args a=fixture(nv,rows[k],streams,(int)pending),saved=a;
            lie_cuda_span g=memory(8,0,4);
            assert(lie_cuda_gdn_round_validate(&a,NULL)==LIE_OK);
            a.front.convention=LIE_GDN_GGUF_TILED;
            assert(lie_cuda_gdn_round_validate(&a,NULL)==LIE_INVALID);
            a.back.convention=a.tree.convention=LIE_GDN_GGUF_TILED;
            assert(lie_cuda_gdn_round_validate(&a,NULL)==LIE_OK);
            a.front.convention=2;
            assert(lie_cuda_gdn_round_validate(&a,NULL)==LIE_INVALID);
            a.front.convention=a.back.convention=a.tree.convention=0;
            reset(UINT_MAX);assert(lie_cuda_gdn_round_enqueue(&a,NULL)==LIE_OK);
            assert(calls==3 && !guarded_calls && stages[0]==0 && stages[1]==1 && stages[2]==2);
            reset(UINT_MAX);assert(lie_cuda_gdn_round_guard_enqueue(&a,g,NULL)==LIE_OK);
            assert(calls==3 && guarded_calls==3);
            for(unsigned j=0;j<3;++j)assert(stages[j]==j && seen_guards[j].data==g.data && seen_guards[j].bytes==g.bytes);
            for(unsigned j=0;j<3;++j){
                reset(j);assert(lie_cuda_gdn_round_guard_enqueue(&a,g,NULL)==LIE_BACKEND_FAILED);
                assert(calls==j+1 && guarded_calls==j+1);
            }
            assert(!memcmp(&a,&saved,sizeof(a)));++good;
        }
    lie_cuda_gdn_round_args a=fixture(24,33,3,1),c;
#define REJECT(change) do { c=a; change; refuse(c); ++refusals; } while(0)
    REJECT(c.abi_version++); REJECT(c.struct_bytes--);
    REJECT(c.front.abi_version++); REJECT(c.back.struct_bytes--);
    REJECT(c.front.rows=0); REJECT(c.front.rows=UINT_MAX);
    REJECT(c.front.nv=47); REJECT(c.front.nk=16);
    REJECT(c.front.streams=0); REJECT(c.front.streams=65536);
    REJECT(c.back.streams=1); REJECT(c.front.epsilon=1e-6f);
    REJECT(c.back.epsilon=NAN); REJECT(c.back.epsilon=INFINITY); REJECT(c.back.epsilon=0);
    REJECT(c.front.stream=NULL); REJECT(c.back.stream=(void *)2);
    REJECT(c.back.launch.device=1); REJECT(c.front.launch.abi_version++);
    REJECT(c.front.launch.grid_x=32); REJECT(c.back.launch.grid_y=23);
    REJECT(c.front.launch.shared_bytes=1023); REJECT(c.back.launch.shared_bytes=515);
    REJECT(c.front.conv_loans.bytes--);
    REJECT(c.front.buffers[LIE_GDN_IO_K].bytes--);
    REJECT(c.back.buffers[LIE_GDN_IO_OUT].bytes--); /* last stage invalid: no first submission */
    REJECT(c.front.buffers[LIE_GDN_IO_Y]=memory(7,0,2));
    REJECT(c.back.buffers[LIE_GDN_IO_Q]=memory(7,0,4));
    REJECT(c.front.buffers[LIE_GDN_IO_Q].data=c.front.buffers[LIE_GDN_IO_P].data);
    REJECT(c.front.buffers[LIE_GDN_IO_BETA].data=c.front.buffers[LIE_GDN_IO_G].data);
    REJECT(c.back.buffers[LIE_GDN_IO_OUT].data=c.back.buffers[LIE_GDN_IO_Y].data);
    REJECT(c.back.buffers[LIE_GDN_IO_XS].data=c.back.buffers[LIE_GDN_IO_NORM_W].data);
    REJECT(c.tree.buffers[LIE_GDN_TREE_Q].data=memory(7,0,c.tree.buffers[LIE_GDN_TREE_Q].bytes).data);
    REJECT(c.back.buffers[LIE_GDN_IO_P].data=memory(7,0,c.back.buffers[LIE_GDN_IO_P].bytes).data);
    REJECT(c.tree.stream=(void *)2); REJECT(c.tree.key_type=LIE_GDN_TREE_BF16);
    REJECT(c.tree.dv=127); REJECT(c.tree.table_mode=0); REJECT(c.tree.save_final=1);
    /* Cross-stage aliases that each separate primitive would otherwise allow. */
    REJECT(c.front.buffers[LIE_GDN_IO_Q].data=c.tree.buffers[LIE_GDN_TREE_PENDING_K].data;
           c.tree.buffers[LIE_GDN_TREE_Q].data=c.front.buffers[LIE_GDN_IO_Q].data);
    REJECT(c.back.buffers[LIE_GDN_IO_OUT].data=c.front.buffers[LIE_GDN_IO_Q].data);
    REJECT(c.back.buffers[LIE_GDN_IO_NORM_W].data=c.front.buffers[LIE_GDN_IO_G].data);
    REJECT(c.back.buffers[LIE_GDN_IO_NORM_W].data=c.tree.buffers[LIE_GDN_TREE_Y].data);
    REJECT(c.front.buffers[LIE_GDN_IO_Q].data=conv[0].data;
           c.tree.buffers[LIE_GDN_TREE_Q].data=c.front.buffers[LIE_GDN_IO_Q].data);
    REJECT(c.front.buffers[LIE_GDN_IO_Q].data=recurrent[0].data;
           c.tree.buffers[LIE_GDN_TREE_Q].data=c.front.buffers[LIE_GDN_IO_Q].data);
    REJECT(c.front.buffers[LIE_GDN_IO_G].data=conv);
    a=fixture(24,33,3,0);
    REJECT(c.front.buffers[LIE_GDN_IO_Q].data=recurrent[0].data;
           c.tree.buffers[LIE_GDN_TREE_Q].data=c.front.buffers[LIE_GDN_IO_Q].data);
    REJECT(c.tree.buffers[LIE_GDN_TREE_Y].data=c.front.buffers[LIE_GDN_IO_P].data;
           c.back.buffers[LIE_GDN_IO_Y].data=c.tree.buffers[LIE_GDN_TREE_Y].data);
#undef REJECT
    lie_cuda_gdn_io_sizes sizes,old;memset(&old,0xa5,sizeof(old)); sizes=old;
    c=a;c.front.rows=UINT_MAX;assert(lie_cuda_gdn_io_layout(&c.front,&sizes,NULL)==LIE_INVALID);
    assert(!memcmp(&sizes,&old,sizeof(old)));
    sizes=old;c=a;c.front.buffers[LIE_GDN_IO_Q].bytes=0;
    assert(lie_cuda_gdn_io_validate(&c.front,&sizes,NULL)==LIE_INVALID);assert(!memcmp(&sizes,&old,sizeof(old)));
    for(unsigned i=0;i<3;++i){
        lie_cuda_span g=i==0 ? a.front.buffers[LIE_GDN_IO_Q] : i==1 ? conv[1] : a.back.buffers[LIE_GDN_IO_NORM_W];
        g.bytes=4;reset(UINT_MAX);assert(lie_cuda_gdn_round_guard_enqueue(&a,g,NULL)==LIE_INVALID);assert(!calls);
    }
    reset(UINT_MAX);assert(lie_cuda_gdn_round_guard_enqueue(&a,(lie_cuda_span){0},NULL)==LIE_INVALID);assert(!calls);
    printf("CPU GDN IO/round contracts: %u geometries, %u refusals; no model inference\n",good,refusals);
    return 0;
}
