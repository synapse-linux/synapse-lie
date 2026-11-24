/* SPDX-License-Identifier: MIT */
#include "expert_cache_internal.h"
#include <stdlib.h>

lie_status lie_expert_cache_stop(lie_expert_cache *c,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    c->info.stopping=1;
    if(c->requests)for(uint32_t i=0;i<c->options.max_requests;++i) {
        ec_request *r=c->requests+i;
        if(r->state==ER_WAIT) {
            c->info.cancelled_requests=ec_add(c->info.cancelled_requests,1);
            ec_drop_request(c,r);
        }
    }
    if(c->io && lie_io_stop(c->io)!=LIE_IO_OK)
        return ec_poison(c,e,"Cannot stop expert I/O worker");
    return LIE_OK;
}
lie_status lie_expert_cache_drain(lie_expert_cache *c,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(!c->info.stopping)return ec_fail(e,LIE_INVALID,"Expert cache drain requires explicit stop");
    if(c->requests)for(uint32_t i=0;i<c->options.max_requests;++i)
        if(c->requests[i].state==ER_BORROWED)
            return ec_fail(e,LIE_INVALID,"Expert cache still has borrowed GPU consumers");
    rc=c->backend.drain(c->backend.context,e);
    if(rc!=LIE_OK)return ec_poison(c,e,"Expert cache drain failed; allocations remain owned");
    c->drained=1;
    /* Retires only submitted device work. Running filesystem callbacks still
     * own their separate staging loans and are collected on I/O readiness. */
    (void)ec_transport_progress(c,e);
    return LIE_OK;
}
lie_status lie_expert_cache_close(lie_expert_cache **out,lie_error *e) {
    if(!out)return ec_fail(e,LIE_INVALID,"Missing expert cache close destination");
    lie_expert_cache *c=*out;if(!c)return LIE_OK;
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    rc=lie_expert_cache_stop(c,e);if(rc!=LIE_OK)return rc;
    (void)ec_transport_progress(c,e);
    if(c->requests)for(uint32_t i=0;i<c->options.max_requests;++i)
        if(c->requests[i].state!=ER_FREE)
            return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert consumer loans or fences remain live");
    for(unsigned i=0;i<EC_STAGE_COUNT;++i)if(c->buffers[i].state!=EB_FREE)
        return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert read or upload remains live; await readiness or explicitly drain");
    if(c->io) {
        lie_io_status io=lie_io_close(&c->io);
        if(io==LIE_IO_BUSY)return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert I/O worker has not retired; await readiness");
        if(io!=LIE_IO_OK)return ec_poison(c,e,"Cannot close expert I/O worker");
    }
    for(unsigned i=0;i<EC_STAGE_COUNT;++i)if(c->buffers[i].raw) {
        rc=c->backend.release(c->backend.context,c->buffers[i].raw,1,e);
        if(rc!=LIE_OK)return rc;
        c->buffers[i].raw=NULL;c->buffers[i].aligned=NULL;
    }
    for(unsigned j=0;j<c->options.part_count;++j)if(c->parts[j]) {
        rc=c->backend.release(c->backend.context,c->parts[j],0,e);
        if(rc!=LIE_OK)return rc;
        c->parts[j]=NULL;
    }
    free(c->background_keys);free(c->proposal);free(c->maps);free(c->requests);free(c->priority);free(c->slots);
    free(c->proposed_key_slot);free(c->key_slot);free(c->sources);free(c);*out=NULL;
    return LIE_OK;
}
