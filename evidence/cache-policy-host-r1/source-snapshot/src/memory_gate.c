/* SPDX-License-Identifier: MIT */
/* Independent bounded C17 implementation of the original admission policy.
 * Provenance and unchanged Python control witness: docs/MEMORY-GATE.md. */
#include "lie/memory_gate.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

struct lie_memory_gate {
    pthread_t owner;
    lie_memory_gate_options options;
    lie_memory_gate_status status;
    uint32_t querying;
};
uint64_t lie_memory_gate_metadata_bytes(void) { return sizeof(lie_memory_gate); }
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status owner(lie_memory_gate *g,uint32_t mutate,lie_error *e) {
    if(!g)return fail(e,LIE_INVALID,"Missing memory gate");
    if(!pthread_equal(g->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Memory gate belongs to another thread");
    if(mutate && g->querying)return fail(e,LIE_INVALID,"Memory gate observation is active");
    return LIE_OK;
}
lie_status lie_memory_gate_create(const lie_memory_gate_options *o,lie_memory_gate **out,lie_error *e) {
    if(!o || !out || *out || o->abi_version!=LIE_MEMORY_GATE_ABI || o->struct_bytes!=sizeof(*o))
        return fail(e,LIE_INVALID,"Invalid memory gate options or destination");
    lie_memory_gate *g=calloc(1,sizeof(*g));
    if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate memory gate metadata");
    g->owner=pthread_self();g->options=*o;
    g->status.room_bytes=o->room_bytes;g->status.reserve_bytes=o->reserve_bytes;
    *out=g;return LIE_OK;
}
lie_status lie_memory_gate_fits(lie_memory_gate *g,uint64_t extra,uint32_t *out,lie_error *e) {
    lie_status r=owner(g,1,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing memory gate fit output");
    const lie_memory_gate_status *s=&g->status;
    /* Subtractions preserve Python's arbitrary-precision comparison on the
     * complete representable input domain, including room below reserve. */
    if(s->reserve_bytes>s->room_bytes || s->held_bytes>s->room_bytes-s->reserve_bytes ||
       extra>s->room_bytes-s->reserve_bytes-s->held_bytes) { *out=0;return LIE_OK; }
    if(!g->options.live) { *out=1;return LIE_OK; }
    uint64_t available=0;g->querying=1;
    r=g->options.live(g->options.context,&available,e);g->querying=0;
    if(r!=LIE_OK)return r;
    /* The first bound already proves extra+reserve <= room <= UINT64_MAX. */
    *out=available>=extra+s->reserve_bytes;return LIE_OK;
}
lie_status lie_memory_gate_take(lie_memory_gate *g,uint64_t extra,lie_error *e) {
    lie_status r=owner(g,1,e);if(r!=LIE_OK)return r;
    if(extra>UINT64_MAX-g->status.held_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Memory gate held counter exceeds range");
    g->status.held_bytes+=extra;return LIE_OK;
}
lie_status lie_memory_gate_give(lie_memory_gate *g,uint64_t freed,lie_error *e) {
    lie_status r=owner(g,1,e);if(r!=LIE_OK)return r;
    g->status.held_bytes=freed>=g->status.held_bytes?0:g->status.held_bytes-freed;return LIE_OK;
}
lie_status lie_memory_gate_count(lie_memory_gate *g,uint64_t waits,uint64_t ends,lie_error *e) {
    lie_status r=owner(g,1,e);if(r!=LIE_OK)return r;
    if(waits>UINT64_MAX-g->status.waits || ends>UINT64_MAX-g->status.ends)
        return fail(e,LIE_RESOURCE_LIMIT,"Memory gate event counters exceed range");
    g->status.waits+=waits;g->status.ends+=ends;return LIE_OK;
}
lie_status lie_memory_gate_snapshot(lie_memory_gate *g,lie_memory_gate_status *out,lie_error *e) {
    lie_status r=owner(g,0,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing memory gate snapshot output");
    *out=g->status;return LIE_OK;
}
lie_status lie_memory_gate_close(lie_memory_gate **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing memory gate handle");
    if(!*handle)return LIE_OK;
    lie_status r=owner(*handle,1,e);if(r!=LIE_OK)return r;
    free(*handle);*handle=NULL;return LIE_OK;
}
