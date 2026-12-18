/* SPDX-License-Identifier: MIT */
#include "hc-up-panel-probe.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static unsigned calls[3],refusals,accepted;
static const void *seen;
static unsigned arm;
static void *seen_stream;
static bool hook_ok=true;
bool lie_qualify_hcp_launch_pack(const lie_hcp_pack *b,void *st) {
    ++calls[0];seen=b;seen_stream=st;return hook_ok;
}
bool lie_qualify_hcp_launch_deferred(const lie_hcp_binding *b,unsigned v,void *st) {
    ++calls[1];seen=b;arm=v;seen_stream=st;return hook_ok;
}
bool lie_qualify_hcp_launch_view(const lie_hcp_binding *b,unsigned v,void *st) {
    ++calls[2];seen=b;arm=v;seen_stream=st;return hook_ok;
}
static unsigned count(void) { return calls[0]+calls[1]+calls[2]; }
static lie_hcp_binding make(unsigned rows,unsigned kind,bool inject) {
    lie_hcp_binding b={0};b.rows=rows;b.kind=kind;b.inject=inject;
    const size_t n=rows;
    const size_t bytes[]={6553600,6553600,n*640,n*40960,n*16,40960,
        n*10240,n*5120,kind==LIE_HCP_VIEW?((n+15)/16)*46080:0,
        inject?163840:0,inject?n*48:0};
    uintptr_t base=0x10000000;
    for (unsigned i=0;i<LIE_HCP_COUNT;++i) {
        if (bytes[i]) b.span[i]=(lie_hcp_span){(void *)base,bytes[i]};
        base+=((bytes[i]+15u)&~(size_t)15u)+16;
    }
    return b;
}
static void reject(const lie_hcp_binding *b,unsigned v) {
    const unsigned before=count();
    assert(!lie_qualify_hcp_submit(b,v,(void *)0x1230));
    assert(before==count());++refusals;
}
int main(void) {
    static unsigned char covered[409600];
    unsigned vectors=0;
    /* Independent enumeration in logical matrix order, not the packer's
     * division chain: all native/packed vector coordinates are covered once. */
    for (unsigned stream=0;stream<4;++stream)
        for (unsigned hidden=0;hidden<2560;++hidden)
            for (unsigned kb=0;kb<10;++kb)
                for (unsigned word=0;word<4;++word) {
                    const unsigned row=hidden*4+stream;
                    const unsigned p=(((row/256)*10+kb)*256+row%256)*4+word;
                    const unsigned source=(stream*2560+hidden)*320+kb*32+word*8;
                    assert(p<409600 && !covered[p]);covered[p]=1;
                    assert(lie_hcp_pack_native_vector(p)==source && source%8==0);
                    assert(source+8<=3276800);++vectors;
                }
    assert(vectors==409600);
    const unsigned rows[]={96,127,128,129,2047,2048,2049};
    reject(NULL,0);
    for (unsigned ri=0;ri<sizeof(rows)/sizeof(rows[0]);++ri)
        for (unsigned kind=0;kind<2;++kind)
            for (unsigned inj=0;inj<(kind==LIE_HCP_DEFERRED?2u:1u);++inj) {
                lie_hcp_binding b=make(rows[ri],kind,inj!=0);
                for (unsigned v=0;v<=LIE_HCP_SSM_PANEL;++v) {
                    if (v==LIE_HCP_SSM_PANEL && (kind!=LIE_HCP_DEFERRED || inj || b.rows!=2048)) {
                        reject(&b,v);
                        continue;
                    }
                    unsigned before=count();
                    assert(lie_qualify_hcp_submit(&b,v,(void *)0x1230));
                    assert(count()==before+1 && seen==&b && arm==v && seen_stream==(void *)0x1230);
                    assert(calls[kind+1]);++accepted;
                    for (unsigned i=0;i<LIE_HCP_COUNT;++i) {
                        lie_hcp_binding bad=b;
                        if (!b.span[i].bytes) {
                            bad.span[i]=(lie_hcp_span){(void *)0x80000000,16};reject(&bad,v);continue;
                        }
                        bad.span[i].data=NULL;reject(&bad,v);
                        bad=b;--bad.span[i].bytes;reject(&bad,v);
                        bad=b;bad.span[i].data=(void *)((uintptr_t)b.span[i].data+1);reject(&bad,v);
                        bad=b;bad.span[i].data=(void *)(UINTPTR_MAX&~(uintptr_t)15);reject(&bad,v);
                        bad=b;bad.span[i].bytes=SIZE_MAX;reject(&bad,v);
                        unsigned j=i==0?1:0;
                        bad=b;bad.span[i].data=b.span[j].data;reject(&bad,v);
                        bad=b;bad.span[i].data=(void *)((uintptr_t)b.span[j].data+16);reject(&bad,v);
                    }
                    lie_hcp_binding bad=b;bad.kind=2;reject(&bad,v);
                    bad=b;bad.rows=95;reject(&bad,v);bad.rows=2050;reject(&bad,v);
                    bad.rows=UINT32_MAX;reject(&bad,v);bad.rows=0;reject(&bad,v);
                    if (kind==LIE_HCP_VIEW) {bad=b;bad.inject=true;reject(&bad,v);}
                }
                reject(&b,LIE_HCP_SSM_PANEL+1);reject(&b,UINT32_MAX);
                hook_ok=false;
                unsigned before=count();assert(!lie_qualify_hcp_submit(&b,1,NULL));
                assert(count()==before+1);hook_ok=true;
            }
    lie_hcp_binding b=make(2048,LIE_HCP_DEFERRED,false);
    lie_hcp_pack pack={b.span[0],b.span[1]};
    assert(lie_qualify_hcp_pack(&pack,NULL) && seen==&pack);
    for (unsigned i=0;i<2;++i) {
        lie_hcp_pack bad=pack;lie_hcp_span *s=i?&bad.packed:&bad.original;
        --s->bytes;unsigned before=count();assert(!lie_qualify_hcp_pack(&bad,NULL));assert(count()==before);
        bad=pack;s=i?&bad.packed:&bad.original;s->data=NULL;
        assert(!lie_qualify_hcp_pack(&bad,NULL) && count()==before);
        bad=pack;s=i?&bad.packed:&bad.original;s->data=(void *)(UINTPTR_MAX&~(uintptr_t)15);
        assert(!lie_qualify_hcp_pack(&bad,NULL) && count()==before);
    }
    unsigned before=count();pack.packed=pack.original;
    assert(!lie_qualify_hcp_pack(&pack,NULL) && count()==before);
    assert(!lie_qualify_hcp_pack(NULL,NULL) && count()==before);
    pack=(lie_hcp_pack){b.span[0],b.span[1]};hook_ok=false;
    assert(!lie_qualify_hcp_pack(&pack,NULL) && count()==before+1);
    printf("PASS: %u vector coordinates, %u accepted consumer dispatches, %u no-enqueue consumer refusals; pack refusals and launch-failure propagation; no GPU\n",vectors,accepted,refusals);
    return 0;
}
