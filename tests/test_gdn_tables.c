/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_gdn_tables.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static lie_cuda_span conv[3][3], state[3][3];
static int32_t held[3][4], ints[256], kept_rows[128], counts[3], kept[3];
static int64_t ptrs[32];
static lie_cuda_gdn_segment segs[3];
static lie_cuda_gdn_tables_args fixture(void) {
    unsigned length[3]={2,5,1}, pending[3]={2,0,3};
    for (unsigned s=0;s<3;++s) {
        held[s][0]=6;held[s][1]=0;held[s][2]=4;
        for (unsigned layer=0;layer<3;++layer) {
            uint64_t at=UINT64_C(0x100000000)+(s*3u+layer)*UINT64_C(0x4000000);
            conv[s][layer]=(lie_cuda_span){(void *)(uintptr_t)at,3u*(2u*8u+24u)*128u*2u};
            state[s][layer]=(lie_cuda_span){(void *)(uintptr_t)(at+UINT64_C(0x2000000)),24u*128u*128u*4u};
        }
        segs[s]=(lie_cuda_gdn_segment){length[s],pending[s],
            pending[s]?(lie_cuda_span){held[s],pending[s]*4u}:(lie_cuda_span){0},
            {conv[s],sizeof(conv[s])},{state[s],sizeof(state[s])}};
    }
    kept[0]=1;kept[1]=3;kept[2]=0;
    return (lie_cuda_gdn_tables_args){LIE_CUDA_GDN_TABLES_ABI,sizeof(lie_cuda_gdn_tables_args),
        3,3,8,24,7,0,{segs,sizeof(segs)}};
}
static void reset(void) {
    memset(ints,0xa5,sizeof(ints));memset(ptrs,0x5a,sizeof(ptrs));
    memset(kept_rows,0xa5,sizeof(kept_rows));memset(counts,0x5a,sizeof(counts));
}
static unsigned refusals;
static void refuse(lie_cuda_gdn_tables_args a, lie_cuda_span i, lie_cuda_span p) {
    int32_t old_i[256];int64_t old_p[32];lie_cuda_gdn_tables_info info,old;
    reset();memcpy(old_i,ints,sizeof(ints));memcpy(old_p,ptrs,sizeof(ptrs));
    memset(&old,0xa5,sizeof(old));info=old;lie_error e={0};
    assert(lie_cuda_gdn_tables_pack(&a,i,p,&info,&e)==LIE_INVALID);
    assert(e.message[0] && !memcmp(&info,&old,sizeof(info)));
    assert(!memcmp(ints,old_i,sizeof(ints)) && !memcmp(ptrs,old_p,sizeof(ptrs)));++refusals;
}
int main(void) {
    lie_cuda_gdn_tables_args a=fixture(),old_a=a;
    lie_cuda_span ib={ints,sizeof(ints)},pb={ptrs,sizeof(ptrs)};
    lie_cuda_gdn_tables_info t;assert(lie_cuda_gdn_tables_layout(&a,&t,NULL)==LIE_OK);
    assert(t.rows==8 && t.streams==3 && t.layers==3 && t.max_rows==5 && !t.slots && t.width==3 && t.folds);
    assert(t.sid==0 && t.windows==8 && t.plan==40 && t.starts==64 && t.held==68 && t.counts==77);
    assert(t.i32_bytes==80u*4u && t.conv==0 && t.state==9 && t.i64_bytes==18u*8u);
    reset();assert(lie_cuda_gdn_tables_pack(&a,ib,pb,&t,NULL)==LIE_OK);
    int32_t starts[]={0,2,7,8},sid[]={0,0,1,1,1,1,1,2};
    int32_t windows[]={0,1,2,3, 1,2,3,4, 0,1,2,5, 1,2,5,6,
                       2,5,6,7, 5,6,7,8, 6,7,8,9, 0,1,2,10};
    assert(!memcmp(ints+t.sid,sid,sizeof(sid)) && !memcmp(ints+t.windows,windows,sizeof(windows)));
    assert(!memcmp(ints+t.starts,starts,sizeof(starts)));
    unsigned base=0;
    for(unsigned s=0;s<3;++s){
        for(unsigned j=0;j<segs[s].rows;++j){
            unsigned row=base+j;assert(ints[t.plan+3u*row]==(int32_t)row);
            assert(ints[t.plan+3u*row+1u]==(j?-2:-1) && ints[t.plan+3u*row+2u]==-1);
        }
        for(unsigned j=0;j<t.width;++j)assert(ints[t.held+s*t.width+j]==(j<segs[s].pending_count?held[s][j]:0));
        assert(ints[t.counts+s]==(int32_t)segs[s].pending_count);base+=segs[s].rows;
        for(unsigned l=0;l<3;++l){
            assert(ptrs[l*3u+s]==(int64_t)(uintptr_t)conv[s][l].data);
            assert(ptrs[t.state+l*3u+s]==(int64_t)(uintptr_t)state[s][l].data);
        }
    }
    for(size_t i=t.i32_bytes/4u;i<256u;++i)assert((uint32_t)ints[i]==UINT32_C(0xa5a5a5a5));
    for(size_t i=t.i64_bytes/8u;i<32u;++i)assert((uint64_t)ptrs[i]==UINT64_C(0x5a5a5a5a5a5a5a5a));
    assert(!memcmp(&a,&old_a,sizeof(a)));
    lie_cuda_gdn_keep_info k;lie_cuda_span kb={kept,sizeof(kept)},rb={kept_rows,sizeof(kept_rows)},cb={counts,sizeof(counts)};
    assert(lie_cuda_gdn_keep_layout(&a,kb,&k,NULL)==LIE_OK);
    assert(k.width==3 && k.next_parity==1 && k.rows_bytes==36 && k.counts_bytes==12);
    reset();assert(lie_cuda_gdn_keep_pack(&a,kb,rb,cb,&k,NULL)==LIE_OK);
    int32_t want[]={0,0,0,2,3,4,0,0,0};
    assert(!memcmp(kept_rows,want,sizeof(want)) && !memcmp(counts,kept,sizeof(kept)) && a.current_parity==0);
    for(unsigned parity=0;parity<2;++parity){
        a.current_parity=parity;memset(kept,0,sizeof(kept));
        assert(lie_cuda_gdn_keep_pack(&a,kb,rb,cb,&k,NULL)==LIE_OK);
        assert(k.width==1 && k.next_parity==1u-parity && k.rows_bytes==12);
        for(unsigned s=0;s<3;++s)assert(!kept_rows[s] && !counts[s]);
    }
    a=fixture();
#define REJECT(...) do { a=fixture(); __VA_ARGS__; refuse(a,ib,pb); } while(0)
    REJECT(a.abi_version++);REJECT(a.struct_bytes--);REJECT(a.streams=0);REJECT(a.streams=65536);
    REJECT(a.layers=0);REJECT(a.layers=UINT_MAX);REJECT(a.nv=47);REJECT(a.nk=16);
    REJECT(a.saved_nodes=0);REJECT(a.saved_nodes=UINT_MAX);REJECT(a.current_parity=2);
    REJECT(a.segments.bytes--);REJECT(a.segments.data=(char *)segs+1);
    REJECT(segs[0].rows=0);REJECT(segs[1].rows=UINT_MAX);
    REJECT(segs[0].pending_count=UINT_MAX);REJECT(segs[0].pending_rows.bytes--);
    REJECT(segs[0].pending_rows.data=(char *)held[0]+1);REJECT(held[0][0]=-1);REJECT(held[0][0]=7);
    REJECT(segs[1].pending_rows=(lie_cuda_span){held[1],4});
    REJECT(segs[0].conv_loans.bytes--);REJECT(segs[0].state_loans.bytes--);
    REJECT(conv[0][0].bytes--);REJECT(state[2][2].bytes--);
    REJECT(conv[1][0].data=(void *)(uintptr_t)UINTPTR_MAX);
    REJECT(state[0][1].data=(void *)(uintptr_t)UINT64_C(0x8000000000000000));
    REJECT(state[1][0].data=(void *)2);
    REJECT(segs[0].conv_loans.data=(char *)conv[0]+1);
#undef REJECT
    a=fixture();refuse(a,(lie_cuda_span){ints,t.i32_bytes-1u},pb);
    refuse(a,ib,(lie_cuda_span){ptrs,t.i64_bytes-1u});
    refuse(a,(lie_cuda_span){(char *)ints+1,sizeof(ints)-1u},pb);
    refuse(a,ib,(lie_cuda_span){ints,sizeof(ints)});
    refuse(a,(lie_cuda_span){segs,t.i32_bytes},pb);
    refuse(a,(lie_cuda_span){held[0],t.i32_bytes},pb);
    refuse(a,(lie_cuda_span){conv[0],t.i32_bytes},pb);
    refuse(a,(lie_cuda_span){state[1],t.i32_bytes},pb);
    refuse(a,ib,(lie_cuda_span){conv[1][0].data,t.i64_bytes});
    /* Reject an aliased info before touching real input memory. */
    lie_cuda_gdn_segment old_segs[3];memcpy(old_segs,segs,sizeof(segs));
    assert(lie_cuda_gdn_tables_layout(&a,(lie_cuda_gdn_tables_info *)segs,NULL)==LIE_INVALID);
    assert(!memcmp(old_segs,segs,sizeof(segs)));
    assert(lie_cuda_gdn_tables_pack(&a,ib,pb,(lie_cuda_gdn_tables_info *)ptrs,NULL)==LIE_INVALID);
    lie_cuda_gdn_keep_info old_k;memset(&old_k,0xa5,sizeof(old_k));
    int32_t old_rows[128],old_counts[3];
#define KEEP_REJECT(change) do { a=fixture(); reset(); change; k=old_k; \
    memcpy(old_rows,kept_rows,sizeof(old_rows));memcpy(old_counts,counts,sizeof(counts)); \
    assert(lie_cuda_gdn_keep_pack(&a,kb,rb,cb,&k,NULL)==LIE_INVALID); \
    assert(!memcmp(&k,&old_k,sizeof(k)) && !memcmp(old_rows,kept_rows,sizeof(old_rows)) && \
           !memcmp(old_counts,counts,sizeof(old_counts))); ++refusals; } while(0)
    KEEP_REJECT(kept[0]=-1);KEEP_REJECT(kept[1]=6);KEEP_REJECT(kb.bytes=11);kb=(lie_cuda_span){kept,sizeof(kept)};
    KEEP_REJECT(rb.bytes=35);rb=(lie_cuda_span){kept_rows,sizeof(kept_rows)};
    KEEP_REJECT(cb.bytes=11);cb=(lie_cuda_span){counts,sizeof(counts)};
    KEEP_REJECT(rb.data=kept);rb=(lie_cuda_span){kept_rows,sizeof(kept_rows)};
    KEEP_REJECT(cb.data=kept);cb=(lie_cuda_span){counts,sizeof(counts)};
    KEEP_REJECT(rb.data=counts);rb=(lie_cuda_span){kept_rows,sizeof(kept_rows)};
#undef KEEP_REJECT
    printf("CPU GDN tables/keep: original chain layout, padding and %u refusals; no inference\n",refusals);
    return 0;
}
