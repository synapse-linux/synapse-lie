/* SPDX-License-Identifier: MIT */
/* HOST transport fixtures, not original-weight arithmetic. */
#include "moe_routed_trace.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qual_mr_trace p;
static lie_qual_mi_trace anchor;
static unsigned copies,drains,writes,fail_copy,fail_drain,fail_write,reenter,cases;
static void *a(unsigned i){return (void *)(uintptr_t)((size_t)(i+1)*0x80000000);}
static void again(void){assert(!lie_qual_mr_destroy(&p)&&!lie_qual_mr_retire(&p));assert(!lie_qual_mr_pack(&p,a(10),a(11),a(12),20480,640,NULL,true));}
static uint32_t copy(void *ctx,void *dst,const void *src,size_t n,void *stream){
    (void)ctx;assert(src&&dst&&n&&stream==NULL);++copies;
    if(dst==p.selected){assert((uintptr_t)src==(uintptr_t)a(0)+2044u*10*4&&n==160);for(unsigned i=0;i<40;++i)p.selected[i]=(int32_t)(i%10);}
    else{((unsigned char *)dst)[0]=1;((unsigned char *)dst)[n-1]=1;}
    if(reenter==1){again();}return copies==fail_copy;
}
static uint32_t drain(void *ctx,void *stream){(void)ctx;assert(stream==NULL);++drains;if(reenter==2)again();return drains==fail_drain;}
static bool write_blob(void *ctx,const char *name,const void *data,size_t n){
    (void)ctx;assert(name&&strchr(name,'/')==NULL&&data==p.scratch&&n&&copies==drains);++writes;
    if(reenter==3){again();}return writes!=fail_write;
}
static void init(void){
    memset(&p,0,sizeof p);memset(&anchor,0,sizeof anchor);anchor.used=10;anchor.sealed=true;
    copies=drains=writes=fail_copy=fail_drain=fail_write=reenter=0;
    assert(lie_qual_mr_init(&p,&anchor,copy,drain,write_blob,NULL));
    assert(!lie_qual_mr_init(&p,&anchor,copy,drain,write_blob,NULL));++cases;
}
static bool step(unsigned i,unsigned kind,bool half){
    lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,128,400,640,2560,false};
    lie_qwen_routed_bindings b={a(6),a(7),a(8),NULL,NULL,a(9),a(2),a(3),a(4),a(10),NULL};
    if(i==0)return lie_qual_mr_compact(&p,a(0),a(1),a(2),a(3),a(4),2048,10,512,NULL,true);
    if(i==1)return lie_qual_mr_routed(&p,&r,&b,NULL,true);
    if(i==2)return lie_qual_mr_pack(&p,a(10),a(11),a(12),20480,640,NULL,true);
    if(i==3){r=(lie_qwen_routed_request){half?LIE_QWEN_ROUTED_Q2_SCALED_HALF:LIE_QWEN_ROUTED_Q2_SCALED,10,48,700,2560,640,false};
        b=(lie_qwen_routed_bindings){a(13),NULL,a(11),a(12),NULL,a(9),a(2),a(4),a(4),half?NULL:a(14),half?a(14):NULL};
        return lie_qual_mr_routed(&p,&r,&b,NULL,true);}
    return lie_qual_mr_final(&p,kind,i==4,a(14),a(15),a(16),a(17),513,a(18),a(19),2,a(20),a(21),a(22),2048,10,2560,4,NULL,true);
}
static void finish(void){
    if(p.pending){assert(!lie_qual_mr_destroy(&p));fail_drain=0;assert(lie_qual_mr_retire(&p));}
    assert(lie_qual_mr_destroy(&p));
}
int main(void){
    unsigned maxcopy=0,maxwrite=0;
    for(unsigned kind=1;kind<=6;++kind){init();for(unsigned i=0;i<6;++i)assert(step(i,kind,kind==5||kind==6));assert(p.sealed&&!p.failed&&p.down_calls==1&&p.pair_calls==1);
        maxcopy=copies;maxwrite=writes;for(unsigned i=0;i<6;++i)assert(step(i,kind,false));assert(copies==maxcopy);finish();}
    /* Refusal at every copy/write frontier includes partial selected-weight
     * gathering. Failed drain retains pending storage until a real drain. */
    for(unsigned f=1;f<=maxcopy;++f)for(unsigned k=0;k<2;++k){init();if(k)fail_drain=f;else fail_copy=f;
        for(unsigned i=0;i<6;++i)(void)step(i,6,true);
        assert(p.failed&&!p.sealed);finish();}
    for(unsigned f=1;f<=maxwrite;++f){init();fail_write=f;for(unsigned i=0;i<6;++i)(void)step(i,6,true);assert(p.failed&&!p.sealed);finish();}
    for(unsigned j=1;j<=3;++j){init();reenter=j;assert(!step(0,1,false)&&p.failed);finish();}
    init();anchor.sealed=false;assert(step(0,1,false)&&!copies&&!p.phase);finish();
    init();anchor.failed=true;assert(!step(0,1,false)&&p.failed);finish();
    init();anchor.used=9;assert(!step(0,1,false)&&p.failed);finish();
    init();assert(step(0,1,false));assert(!step(0,1,false)&&p.failed);finish();
    init();assert(step(0,1,false));p.selected[3]=512;assert(!step(1,1,false)&&p.failed);finish();
    init();assert(step(0,1,false)&&step(1,1,false)&&step(1,1,false));assert(!step(1,1,false)&&p.failed);finish();
    init();assert(!lie_qual_mr_compact(&p,(int32_t *)(UINTPTR_MAX-8),a(1),a(2),a(3),a(4),2048,10,512,NULL,true)&&p.failed);finish();
    init();assert(step(0,1,false));assert(!lie_qual_mr_routed(&p,NULL,NULL,NULL,true)&&p.failed);finish();
    init();for(unsigned i=0;i<4;++i)assert(step(i,1,false));assert(step(4,1,false));assert(!step(4,1,false)&&p.failed);finish();
    printf("HOST routed transport/lifetime controls: %u passed; no GPU/model arithmetic\n",cases);return 0;
}
