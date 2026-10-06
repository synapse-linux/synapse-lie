/* SPDX-License-Identifier: MIT */
/* Admission metadata/lifetime fixture only; no model or device work. */
#include "lie/memory_gate.h"
#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

typedef struct { uint64_t available,calls;lie_status error;lie_memory_gate *gate;uint32_t reenter; } live_context;
static lie_status live(void *context,uint64_t *out,lie_error *e) {
    live_context *c=context;++c->calls;
    if(c->reenter) {
        lie_memory_gate_status status;uint32_t fitted=19;lie_memory_gate *loan=c->gate;
        assert(lie_memory_gate_snapshot(c->gate,&status,e)==LIE_OK);
        assert(lie_memory_gate_fits(c->gate,0,&fitted,e)==LIE_INVALID && fitted==19);
        assert(lie_memory_gate_take(c->gate,1,e)==LIE_INVALID);
        assert(lie_memory_gate_give(c->gate,1,e)==LIE_INVALID);
        assert(lie_memory_gate_count(c->gate,1,1,e)==LIE_INVALID);
        assert(lie_memory_gate_close(&loan,e)==LIE_INVALID && loan==c->gate);
    }
    *out=c->available;return c->error;
}
static lie_memory_gate *create(uint64_t room,uint64_t reserve,live_context *context) {
    lie_memory_gate_options options={1,sizeof(options),room,reserve,context?live:NULL,context};
    lie_memory_gate *g=NULL;assert(lie_memory_gate_create(&options,&g,NULL)==LIE_OK);
    options.room_bytes=0;options.reserve_bytes=UINT64_MAX;options.live=NULL;
    if(context)context->gate=g;
    return g;
}
static lie_memory_gate_status snapshot(lie_memory_gate *g) {
    lie_memory_gate_status s;assert(lie_memory_gate_snapshot(g,&s,NULL)==LIE_OK);return s;
}
static uint32_t fits(lie_memory_gate *g,uint64_t bytes) {
    uint32_t value=9;assert(lie_memory_gate_fits(g,bytes,&value,NULL)==LIE_OK && value<=1);return value;
}
static void *foreign(void *context) {
    lie_memory_gate *g=context,*loan=g;uint32_t out=9;lie_memory_gate_status s={.held_bytes=77};
    assert(lie_memory_gate_fits(g,0,&out,NULL)==LIE_WRONG_OWNER && out==9);
    assert(lie_memory_gate_take(g,0,NULL)==LIE_WRONG_OWNER);
    assert(lie_memory_gate_give(g,0,NULL)==LIE_WRONG_OWNER);
    assert(lie_memory_gate_count(g,0,0,NULL)==LIE_WRONG_OWNER);
    assert(lie_memory_gate_snapshot(g,&s,NULL)==LIE_WRONG_OWNER && s.held_bytes==77);
    assert(lie_memory_gate_close(&loan,NULL)==LIE_WRONG_OWNER && loan==g);return NULL;
}
static void controls(void) {
    lie_memory_gate *g=NULL;lie_memory_gate_options options={1,sizeof(options),100,10,NULL,NULL};
    options.abi_version=2;assert(lie_memory_gate_create(&options,&g,NULL)==LIE_INVALID && !g);
    options.abi_version=1;options.struct_bytes=0;assert(lie_memory_gate_create(&options,&g,NULL)==LIE_INVALID && !g);
    assert(lie_memory_gate_create(NULL,&g,NULL)==LIE_INVALID && !g);
    assert(lie_memory_gate_close(NULL,NULL)==LIE_INVALID);
    assert(lie_memory_gate_close(&g,NULL)==LIE_OK);
    g=create(100,10,NULL);assert(fits(g,0) && fits(g,90) && !fits(g,91));
    assert(lie_memory_gate_take(g,90,NULL)==LIE_OK && fits(g,0) && !fits(g,1));
    assert(lie_memory_gate_give(g,UINT64_MAX,NULL)==LIE_OK && !snapshot(g).held_bytes);
    assert(lie_memory_gate_take(g,UINT64_MAX,NULL)==LIE_OK);
    assert(!fits(g,0) && lie_memory_gate_take(g,1,NULL)==LIE_RESOURCE_LIMIT && snapshot(g).held_bytes==UINT64_MAX);
    assert(lie_memory_gate_count(g,UINT64_MAX,5,NULL)==LIE_OK);
    assert(lie_memory_gate_count(g,1,1,NULL)==LIE_RESOURCE_LIMIT);
    assert(snapshot(g).waits==UINT64_MAX && snapshot(g).ends==5);
    assert(lie_memory_gate_fits(g,0,NULL,NULL)==LIE_INVALID && lie_memory_gate_snapshot(g,NULL,NULL)==LIE_INVALID);
    pthread_t thread;assert(!pthread_create(&thread,NULL,foreign,g) && !pthread_join(thread,NULL));
    assert(lie_memory_gate_close(&g,NULL)==LIE_OK && !g);
    live_context c={.available=100};g=create(100,10,&c);
    assert(!c.calls && fits(g,90) && c.calls==1);
    c.available=99;assert(!fits(g,90) && c.calls==2);
    assert(!fits(g,91) && c.calls==2);
    uint32_t out=99;c.error=LIE_RESOURCE_LIMIT;
    lie_memory_gate_status before=snapshot(g);
    assert(lie_memory_gate_fits(g,0,&out,NULL)==LIE_RESOURCE_LIMIT && out==99);
    lie_memory_gate_status after=snapshot(g);assert(!memcmp(&before,&after,sizeof(before)));
    c.error=LIE_OK;c.reenter=1;assert(fits(g,0));
    assert(lie_memory_gate_close(&g,NULL)==LIE_OK && !g);
    c=(live_context){.available=UINT64_MAX};g=create(0,1,&c);
    assert(!fits(g,0) && !c.calls);assert(lie_memory_gate_close(&g,NULL)==LIE_OK);
    g=create(UINT64_MAX,UINT64_MAX,&c);assert(fits(g,0) && !fits(g,1));
    assert(lie_memory_gate_close(&g,NULL)==LIE_OK);
}
static uint64_t random_value(uint64_t *seed) {
    *seed^=*seed<<13;*seed^=*seed>>7;*seed^=*seed<<17;return *seed;
}
static void trace(void) {
    const uint64_t rooms[]={0,9,100,100,UINT64_MAX,UINT64_MAX,UINT64_C(34359738368),UINT64_C(34359738368)};
    const uint64_t reserves[]={0,10,10,10,UINT64_MAX,1,UINT64_C(2147483648),UINT64_C(2147483648)};
    uint64_t seed=UINT64_C(0xa53bc1a91d28e4f7);unsigned records=0;fputs("[",stdout);
    for(unsigned scenario=0;scenario<8;++scenario) {
        uint32_t observing=scenario%2;live_context c={0};lie_memory_gate *g=create(rooms[scenario],reserves[scenario],observing?&c:NULL);
        for(unsigned step=0;step<256;++step) {
            uint32_t operation=step%4;uint64_t a=random_value(&seed),b=0;
            lie_memory_gate_status before=snapshot(g);c.available=random_value(&seed);
            if(step&4u) { a&=UINT64_C(0xfffffffff);c.available&=UINT64_C(0xfffffffff); }
            if(operation==0 && !(step&15u)) { a=0;c.available=reserves[scenario]; }
            if(operation==1 && a>UINT64_MAX-before.held_bytes)a=UINT64_MAX-before.held_bytes;
            if(operation==3) { a&=1;b=random_value(&seed)&1; }
            uint32_t fitted=0;const char *name=NULL;
            switch(operation) {
            case 0:name="fits";fitted=fits(g,a);break;
            case 1:name="take";assert(lie_memory_gate_take(g,a,NULL)==LIE_OK);break;
            case 2:name="give";assert(lie_memory_gate_give(g,a,NULL)==LIE_OK);break;
            default:name="count";assert(lie_memory_gate_count(g,a,b,NULL)==LIE_OK);break;
            }
            lie_memory_gate_status s=snapshot(g);
            printf("%s{\"case\":%u,\"room\":%"PRIu64",\"reserve\":%"PRIu64",\"live\":%s,\"operation\":\"%s\",\"a\":%"PRIu64",\"b\":%"PRIu64",\"available\":%"PRIu64",\"fit\":%u,\"held\":%"PRIu64",\"waits\":%"PRIu64",\"ends\":%"PRIu64",\"live_calls\":%"PRIu64"}",
                   records++?",":"",scenario,s.room_bytes,s.reserve_bytes,observing?"true":"false",name,a,b,c.available,fitted,s.held_bytes,s.waits,s.ends,c.calls);
        }
        assert(lie_memory_gate_close(&g,NULL)==LIE_OK && !g);
    }
    fputs("]\n",stdout);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--trace")) { trace();return 0; }
    assert(argc==1);controls();puts("Memory gate arithmetic and ownership controls passed");return 0;
}
