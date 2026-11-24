/* SPDX-License-Identifier: MIT */
#include "core_execution.h"
#include <stdatomic.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CALL_FREE,CALL_NEXT,CALL_REQUEST,CALL_WEIGHTS,CALL_DEVICE,CALL_RESULT };
#define CORE_EXEC_PIECE (8u*1024u*1024u)
typedef struct {
    uint32_t state,cancelled,cancel_sent,count,offset,window,prefetch,current_stage,next_stage;
    uint64_t id,numerical,serial,last_serial;
    uintptr_t queue;
    lie_region_call call;
    lie_expert_ticket weights;
    uint32_t *keys;
} execution_call;
struct lie_core_execution {
    lie_model *model;
    pthread_t owner;
    lie_region_api api;
    lie_region_resources resources;
    lie_expert_stream_options options;
    lie_expert_cache *cache;
    execution_call *calls;
    uint32_t *keys,*scratch;
    unsigned char *fixed;
    uint32_t capacity,slots,pinned,window_limit,submit_limit;
    uint32_t failed,drained,stopping,admitted,boot_ready,boot_phase,boot_cursor,seeded,device_failed,io_failed;
    uint32_t resident_count,seed_limit,boot_pin;
    lie_expert_ticket background;
    lie_error error;
    lie_core_execution_info info;
};
static _Atomic uint64_t next_call=0;
static lie_status error(lie_error *e,lie_status code,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return code;
}
static lie_status check_owner(const lie_core_execution *x,lie_error *e) {
    if(!x)return error(e,LIE_INVALID,"Missing core execution owner");
    return pthread_equal(x->owner,pthread_self())?LIE_OK:
        error(e,LIE_WRONG_OWNER,"Core execution belongs to another creator");
}
static uint64_t add(uint64_t a,uint64_t b) {return UINT64_MAX-a<b?UINT64_MAX:a+b;}
static uint64_t generation(void) {
    uint64_t old=atomic_load(&next_call);
    while(old!=UINT64_MAX)if(atomic_compare_exchange_weak(&next_call,&old,old+1))return old+1;
    return 0;
}
static execution_call *lookup(lie_core_execution *x,uint64_t id) {
    if(x && id)for(uint32_t i=0;i<x->capacity;++i)
        if(x->calls[i].state!=CALL_FREE && x->calls[i].id==id)return x->calls+i;
    return NULL;
}
static lie_status fail(lie_core_execution *x,lie_error *e,const char *text) {
    if(!x->failed) {x->failed=1;snprintf(x->error.message,sizeof(x->error.message),"%s",text&&*text?text:"core_execution_failed");}
    if(e)*e=x->error;
    return LIE_BACKEND_FAILED;
}
static lie_status failed(lie_core_execution *x,lie_error *e,const char *fallback) {
    char message[256];snprintf(message,sizeof(message),"%s",e&&e->message[0]?e->message:fallback);
    return fail(x,e,message);
}
static lie_status unwind(lie_core_execution *x,lie_error *e) {
    x->stopping=1;
    if(x->calls)for(uint32_t i=0;i<x->capacity;++i) {
        execution_call *c=x->calls+i;
        if(c->state==CALL_FREE || !c->numerical || c->cancel_sent)continue;
        c->cancelled=c->cancel_sent=1;
        lie_error ignored={0};(void)x->api.cancel(x->model,c->numerical,&ignored);
    }
    if(x->cache)(void)lie_expert_cache_stop(x->cache,NULL);
    if(!x->drained) {
        lie_status rc=x->api.drain(x->model,e);
        if(rc!=LIE_OK)return failed(x,e,"core_execution_drain_failed");
        if(x->cache) {
            rc=lie_expert_cache_drain(x->cache,e);
            if(rc!=LIE_OK)return failed(x,e,"core_weight_drain_failed");
        }
        x->drained=1;
    }
    return LIE_OK;
}
static uint32_t layer_selected(const lie_core_execution *x,uint32_t layer) {
    uint32_t lo=0,hi=x->resident_count;
    while(lo<hi) {uint32_t mid=lo+(hi-lo)/2;
        if(x->resources.resident_layers[mid]<layer)lo=mid+1;else hi=mid;}
    return lo<x->resident_count && x->resources.resident_layers[lo]==layer;
}
static lie_status validate(const lie_region_api *a,const lie_region_resources *r,
    const lie_expert_stream_options *o,uint32_t width,lie_error *e) {
    if(!a || !r || !o || !width || width>LIE_CORE_JOBS ||
       a->abi_version!=LIE_REGION_EXECUTION_ABI || a->struct_bytes!=sizeof(*a) || a->ready_fd<0 ||
       !a->admit || !a->begin || !a->next || !a->submit || !a->poll || !a->advance ||
       !a->finish || !a->cancel || !a->release || !a->progress || !a->drain ||
       r->abi_version!=LIE_REGION_EXECUTION_ABI || r->struct_bytes!=sizeof(*r) ||
       !r->catalogue || !r->source_count || r->source_count>LIE_EXPERT_CACHE_MAX_SOURCES ||
       !r->part_count || r->part_count>LIE_EXPERT_CACHE_PARTS || !r->max_keys ||
       r->max_keys>LIE_EXPERT_CACHE_MAX_SOURCES || r->max_window_keys>r->max_keys || r->max_calls<width ||
       !r->minimum_live_bundles || r->minimum_live_bundles>r->source_count ||
       !r->model_domain || !r->available_bytes || !r->recommended_bytes ||
       r->resident_layer_count>r->source_count ||
       (r->resident_layer_count && !r->resident_layers) || r->seed_count>r->source_count ||
       (r->seed_count && !r->seed_keys) || r->automatic_resident_layers>r->resident_layer_count)
        return error(e,LIE_INVALID,"Invalid common-core execution resources or readiness contract");
    for(uint32_t i=1;i<r->resident_layer_count;++i)if(r->resident_layers[i]<=r->resident_layers[i-1])
        return error(e,LIE_INVALID,"Resident stage catalogue is not ordered and unique");
    for(uint32_t i=0;i<r->seed_count;++i)if(r->seed_keys[i]>=r->source_count)
        return error(e,LIE_INVALID,"Seed key is outside the loaded model catalogue");
    if(fcntl(a->ready_fd,F_GETFD)<0)return error(e,LIE_INVALID,"Execution readiness descriptor is closed");
    lie_status rc=lie_expert_stream_options_check(o,r->topology,e);if(rc!=LIE_OK)return rc;
    if(!o->enabled)return error(e,LIE_INVALID,"Core-managed execution requires explicit streaming admission");
    if(o->preload_experts && !r->seed_count)return error(e,LIE_UNSUPPORTED,"Requested preload has no model-bound seed catalogue");
    return LIE_OK;
}
lie_status lie_core_execution_create(lie_model *model,const lie_region_api *a,
    const lie_region_resources *r,const lie_expert_stream_options *o,uint32_t width,
    uint64_t core_host_reserve,lie_core_execution **out,lie_error *e) {
    if(!model || !out || *out)return error(e,LIE_INVALID,"Invalid common-core execution owner destination");
    lie_status rc=validate(a,r,o,width,e);if(rc!=LIE_OK)return rc;
    uint64_t owner_bytes=sizeof(lie_core_execution)+(uint64_t)width*sizeof(execution_call)+
        ((uint64_t)width+1u)*r->max_keys*sizeof(uint32_t)+r->source_count;
    if(owner_bytes>SIZE_MAX || owner_bytes>=r->host_metadata_budget)
        return error(e,LIE_RESOURCE_LIMIT,"Core execution descriptors exceed the metadata budget");
    lie_expert_cache_options co={.abi_version=LIE_EXPERT_CACHE_ABI,.struct_bytes=sizeof(co),
        .slots=1,.max_requests=width+2,.max_routes=r->max_keys,.piece_bytes=CORE_EXEC_PIECE,
        .part_count=r->part_count,.topology=r->topology,.model_domain=r->model_domain,
        .metadata_budget_bytes=r->host_metadata_budget-owner_bytes,
        .device_budget_bytes=UINT64_MAX,.staging_budget_bytes=r->host_staging_budget};
    lie_expert_cache_sizes sizes={0};
    rc=lie_expert_cache_plan(&co,r->catalogue,r->source_count,&sizes,e);if(rc!=LIE_OK)return rc;
    uint64_t stride=0;for(uint32_t i=0;i<r->part_count;++i)stride=add(stride,sizes.stride[i]);
    uint64_t target=(r->recommended_bytes/100u)*80u+(r->recommended_bytes%100u)*80u/100u;
    if(target>r->available_bytes)target=r->available_bytes;
    uint64_t reserved=r->reserved_bytes;
    if(r->topology==LIE_EXPERT_TOPOLOGY_UNIFIED) {
        reserved=add(reserved,core_host_reserve);
        reserved=add(reserved,r->host_metadata_budget);
        reserved=add(reserved,r->host_staging_budget);
        reserved=add(reserved,sizes.worker_stack_bytes);
    }
    if(target<=reserved || !stride || stride==UINT64_MAX)
        return error(e,LIE_RESOURCE_LIMIT,"No admitted physical room for streamed weight bundles");
    uint64_t room=target-reserved,slots=room/stride;
    if(o->cache_bytes && o->cache_bytes/stride<slots)slots=o->cache_bytes/stride;
    if(o->cache_experts && o->cache_experts<slots)slots=o->cache_experts;
    if(slots>r->source_count)slots=r->source_count;
    if(slots<r->minimum_live_bundles)return error(e,LIE_RESOURCE_LIMIT,"Streamed cache cannot admit the minimum live bundle set");
    co.slots=(uint32_t)slots;co.device_budget_bytes=room;
    rc=lie_expert_cache_plan(&co,r->catalogue,r->source_count,&sizes,e);if(rc!=LIE_OK)return rc;
    uint32_t residents=lie_expert_stream_full_layers_set(o)||o->full_layers?o->full_layers:r->automatic_resident_layers;
    if(residents>r->resident_layer_count)
        return error(e,LIE_UNSUPPORTED,"Requested full resident stages are not described by this model");
    uint32_t pinned=0,stage=0,found=0;
    for(uint32_t i=0;i<r->source_count;++i) {
        while(stage<residents && r->resident_layers[stage]<r->catalogue[i].layer) {
            if(!found)return error(e,LIE_INVALID,"Resident stage has no source bundles");
            ++stage;found=0;
        }
        if(stage<residents && r->resident_layers[stage]==r->catalogue[i].layer) {
            ++found;++pinned;
            if(pinned>co.slots)return error(e,LIE_RESOURCE_LIMIT,"Resident stages exceed the admitted weight cache");
        }
    }
    while(stage<residents) {
        if(!found)return error(e,LIE_INVALID,"Resident stage has no source bundles");
        ++stage;found=0;
    }
    if(pinned<r->source_count && r->minimum_live_bundles>co.slots-pinned)
        return error(e,LIE_RESOURCE_LIMIT,"Resident stages leave no minimum dynamic weight window");
    lie_core_execution *x=calloc(1,sizeof(*x));
    if(!x)return error(e,LIE_RESOURCE_LIMIT,"Cannot allocate core execution owner");
    x->model=model;x->owner=pthread_self();x->api=*a;x->resources=*r;x->options=*o;x->capacity=width;
    x->info.cache_bytes=sizes.device_bytes;
    x->slots=co.slots;x->resident_count=residents;x->window_limit=co.slots-pinned;
    if(!x->window_limit)x->window_limit=co.slots;
    x->submit_limit=r->max_window_keys && r->max_window_keys<x->window_limit
        ? r->max_window_keys : x->window_limit;
    x->seed_limit=o->preload_experts?o->preload_experts:r->automatic_seed_limit;
    if(x->seed_limit>r->seed_count)x->seed_limit=r->seed_count;
    if(x->seed_limit>co.slots-pinned)x->seed_limit=co.slots-pinned;
    if(o->cold)x->seed_limit=0;
    x->calls=calloc(width,sizeof(*x->calls));
    x->keys=calloc((size_t)width*r->max_keys,sizeof(*x->keys));
    x->scratch=calloc(r->max_keys,sizeof(*x->scratch));
    x->fixed=calloc(r->source_count,1);
    if(!x->calls || !x->keys || !x->scratch || !x->fixed) {
        free(x->fixed);free(x->scratch);free(x->keys);free(x->calls);free(x);
        return error(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded common-core execution descriptors");
    }
    for(uint32_t i=0;i<width;++i)x->calls[i].keys=x->keys+(size_t)i*r->max_keys;
    for(uint32_t i=0;i<r->source_count;++i)x->fixed[i]=(unsigned char)layer_selected(x,r->catalogue[i].layer);
    for(uint32_t i=0;i<r->seed_count;++i) {
        uint32_t key=r->seed_keys[i];
        if(x->fixed[key]&2u) {
            free(x->fixed);free(x->scratch);free(x->keys);free(x->calls);free(x);
            return error(e,LIE_INVALID,"Seed catalogue contains a duplicate model key");
        }
        x->fixed[key]|=2u;
    }
    for(uint32_t i=0;i<r->source_count;++i)x->fixed[i]&=1u;
    *out=x;
    rc=lie_expert_cache_create(&co,r->catalogue,r->source_count,&r->memory,NULL,NULL,&x->cache,e);
    if(rc!=LIE_OK)return failed(x,e,"core_weight_cache_create_failed");
    rc=a->admit(model,e);if(rc!=LIE_OK)return failed(x,e,"core_numerical_resource_admission_failed");
    x->admitted=1;return LIE_OK;
}
int lie_core_execution_io_fd(const lie_core_execution *x) {return x&&!x->io_failed?lie_expert_cache_fd(x->cache):-1;}
int lie_core_execution_device_fd(const lie_core_execution *x) {return x&&!x->device_failed?x->api.ready_fd:-1;}
lie_status lie_core_execution_readiness_failed(lie_core_execution *x,int fd,lie_error *e) {
    if(!x)return error(e,LIE_INVALID,"Missing failed execution readiness owner");
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    if(fd==x->api.ready_fd)x->device_failed=1;
    if(fd==lie_expert_cache_fd(x->cache))x->io_failed=1;
    /* Never spin on a permanently failed descriptor while drain retains work. */
    return lie_core_execution_abort(x,"Core execution readiness descriptor failed",e);
}
lie_status lie_core_execution_progress(lie_core_execution *x,lie_error *e) {
    if(!x)return error(e,LIE_INVALID,"Missing core execution owner");
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    lie_status rc=x->api.progress(x->model,e);
    if(rc!=LIE_OK)(void)failed(x,e,"execution_readiness_failed");
    if(x->cache) {
        rc=lie_expert_cache_progress(x->cache,e);
        if(rc!=LIE_OK)(void)failed(x,e,"weight_readiness_failed");
    }
    if(x->failed) {(void)unwind(x,e);return fail(x,e,"core_execution_failed");}
    if(x->boot_ready && x->background.generation) {
        lie_expert_ticket_info hint={0};
        rc=lie_expert_cache_ticket_snapshot(x->cache,x->background,&hint,e);
        if(rc!=LIE_OK)return failed(x,e,"prefetch_ticket_invalid");
        if(hint.ready) {
            rc=lie_expert_cache_cancel(x->cache,x->background,e);
            if(rc!=LIE_OK)return failed(x,e,"prefetch_retirement_failed");
            x->background=(lie_expert_ticket){0};
        }
    }
    return LIE_OK;
}
lie_status lie_core_execution_bootstrap(lie_core_execution *x,uint32_t stop,uint32_t *ready,uint32_t *changed,lie_error *e) {
    if(!x || !ready || !changed || stop>1)return error(e,LIE_INVALID,"Invalid core execution startup");
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    *ready=*changed=0;
    if(stop) {x->stopping=1;(void)unwind(x,e);return LIE_CANCELLED;}
    lie_status rc=lie_core_execution_progress(x,e);if(rc!=LIE_OK)return rc;
    if(x->boot_ready) {*ready=1;return LIE_OK;}
    if(x->background.generation) {
        lie_expert_ticket_info info={0};
        rc=lie_expert_cache_ticket_snapshot(x->cache,x->background,&info,e);if(rc!=LIE_OK)return failed(x,e,"startup_weight_ticket_invalid");
        if(!info.ready)return LIE_OK;
        rc=x->boot_pin?lie_expert_cache_pin(x->cache,x->background,e):lie_expert_cache_cancel(x->cache,x->background,e);
        if(rc!=LIE_OK)return failed(x,e,"startup_weight_retirement_failed");
        x->background=(lie_expert_ticket){0};*changed=1;
    }
    for(;;) {
        uint32_t n=0;
        if(x->boot_phase==0) {
            while(x->boot_cursor<x->resources.source_count && n<x->resources.max_keys && n<x->slots) {
                uint32_t key=x->boot_cursor++;if(x->fixed[key])x->scratch[n++]=key;
            }
            if(!n) {x->boot_phase=1;x->boot_cursor=0;continue;}
            x->pinned+=n;x->boot_pin=1;
        } else if(x->boot_phase==1) {
            while(x->boot_cursor<x->resources.seed_count && x->seeded<x->seed_limit &&
                  n<x->resources.max_keys && n<x->window_limit) {
                uint32_t key=x->resources.seed_keys[x->boot_cursor++];
                if(!x->fixed[key]) {x->scratch[n++]=key;++x->seeded;}
            }
            if(!n) {x->boot_phase=2;continue;}
            x->boot_pin=0;
        } else {x->boot_ready=1;*ready=1;return LIE_OK;}
        rc=lie_expert_cache_request(x->cache,LIE_EXPERT_SEED,x->scratch,n,&x->background,e);
        if(rc!=LIE_OK)return failed(x,e,"startup_weight_admission_failed");
        *changed=1;rc=lie_expert_cache_progress(x->cache,e);
        return rc==LIE_OK?LIE_OK:failed(x,e,"startup_weight_progress_failed");
    }
}
lie_status lie_core_execution_begin(lie_core_execution *x,const lie_region_call *call,
    uint64_t *out,lie_error *e) {
    if(!x || !call || !out || *out || !call->rows || call->rows>LIE_DECODE_MAX_ROWS ||
       call->phase>LIE_REGION_DECODE || call->phase<LIE_REGION_PREFILL ||
       (call->phase==LIE_REGION_PREFILL && (call->rows!=1 || !call->prefix || !call->prefix_count)) ||
       (call->phase==LIE_REGION_DECODE && (call->prefix || call->prefix_count)))
        return error(e,LIE_INVALID,"Invalid common-core execution call");
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    if(x->failed)return fail(x,e,"core_execution_failed");
    if(!x->boot_ready || x->stopping)return error(e,LIE_CANCELLED,"Core execution is not accepting calls");
    for(uint32_t row=0;row<call->rows;++row) {
        if(!call->sequences[row])return error(e,LIE_INVALID,"Missing execution sequence");
        for(uint32_t other=0;other<row;++other)if(call->sequences[other]==call->sequences[row])
            return error(e,LIE_INVALID,"Repeated execution sequence");
        for(uint32_t i=0;i<x->capacity;++i)if(x->calls[i].state!=CALL_FREE)
            for(uint32_t j=0;j<x->calls[i].call.rows;++j)
                if(x->calls[i].call.sequences[j]==call->sequences[row])
                    return error(e,LIE_RESOURCE_LIMIT,"Sequence already has an in-flight execution call");
    }
    execution_call *c=NULL;
    for(uint32_t i=0;i<x->capacity;++i)if(x->calls[i].state==CALL_FREE) {c=x->calls+i;break;}
    if(!c)return error(e,LIE_RESOURCE_LIMIT,"Core execution call slots are occupied");
    uint64_t id=generation();if(!id)return fail(x,e,"Core execution identity exhausted");
    uint32_t *keys=c->keys;*c=(execution_call){.keys=keys,.id=id,.call=*call,.state=CALL_NEXT};
    lie_status rc=x->api.begin(x->model,&c->call,&c->numerical,e);
    if(rc==LIE_RESOURCE_LIMIT && !c->numerical) {
        uint32_t *storage=c->keys;*c=(execution_call){.keys=storage};uint32_t active=0;
        for(uint32_t i=0;i<x->capacity;++i)active+=x->calls[i].state!=CALL_FREE;
        if(!active)return fail(x,e,"Numerical executor refused its admitted idle call capacity");
        return rc;
    }
    if(c->numerical)x->info.calls_started[call->phase]=add(x->info.calls_started[call->phase],1);
    if(rc!=LIE_OK || !c->numerical) {
        if(c->numerical)*out=id;
        else {uint32_t *storage=c->keys;*c=(execution_call){.keys=storage};}
        return failed(x,e,"numerical_execution_begin_failed");
    }
    *out=id;return LIE_OK;
}
lie_status lie_core_execution_cancel(lie_core_execution *x,uint64_t id,lie_error *e) {
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    execution_call *c=lookup(x,id);
    if(!c)return error(e,LIE_INVALID,"Stale core execution call");
    c->cancelled=1;
    if(!c->cancel_sent) {
        c->cancel_sent=1;lie_status rc=x->api.cancel(x->model,c->numerical,e);
        if(rc!=LIE_OK)return failed(x,e,"numerical_execution_cancel_failed");
    }
    return LIE_OK;
}
lie_status lie_core_execution_abort(lie_core_execution *x,const char *text,lie_error *e) {
    if(!x)return error(e,LIE_INVALID,"Missing core execution abort owner");
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    (void)fail(x,e,text);(void)unwind(x,e);return LIE_BACKEND_FAILED;
}
static lie_status release_call(lie_core_execution *x,execution_call *c,uint32_t *done,
    lie_region_result *result,lie_status status,lie_error *e) {
    lie_status rc=x->api.release(x->model,c->numerical,e);
    if(rc!=LIE_OK) {status=LIE_BACKEND_FAILED;(void)failed(x,e,"numerical_execution_release_failed");}
    result->status=status;result->rows=c->call.rows;
    x->info.calls_finished[c->call.phase]=add(x->info.calls_finished[c->call.phase],1);
    uint32_t *keys=c->keys;*c=(execution_call){.keys=keys};*done=1;
    return status==LIE_BACKEND_FAILED?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_core_execution_step(lie_core_execution *x,uint64_t id,uint32_t *done,
    uint32_t *changed,lie_region_result *out,lie_error *e) {
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    execution_call *c=lookup(x,id);
    if(!c || !done || !changed || !out)return error(e,LIE_INVALID,"Invalid core execution progress ticket");
    *done=*changed=0;
    if(x->failed) {
        if(unwind(x,e)!=LIE_OK)return fail(x,e,"core_execution_failed");
        lie_region_result result={0};lie_status rc=release_call(x,c,done,&result,LIE_BACKEND_FAILED,e);
        *out=result;*changed=1;return rc;
    }
    if(c->cancelled && c->state!=CALL_DEVICE) {
        if(c->weights.generation) {
            lie_status rc=lie_expert_cache_cancel(x->cache,c->weights,e);
            if(rc!=LIE_OK)return failed(x,e,"cancel_weight_release_failed");
            c->weights=(lie_expert_ticket){0};
        }
        lie_region_result result={0};lie_status rc=release_call(x,c,done,&result,LIE_CANCELLED,e);
        *out=result;*changed=1;return rc;
    }
    if(c->state==CALL_NEXT) {
        lie_region_region region={0};lie_status rc=x->api.next(x->model,c->numerical,&region,e);
        if(rc!=LIE_OK)return failed(x,e,"numerical_dependency_description_failed");
        if(region.complete) {
            if(region.complete!=1 || region.count || region.keys || region.consumer_queue)
                return fail(x,e,"Invalid complete numerical dependency");
            c->state=CALL_RESULT;
        } else {
            if(!region.serial || region.serial<=c->last_serial || !region.consumer_queue ||
               region.prefetch_next>1 || region.count>x->resources.max_keys || (region.count && !region.keys))
                return fail(x,e,"Invalid or replayed numerical dependency");
            for(uint32_t i=0;i<region.count;++i)if(region.keys[i]>=x->resources.source_count)
                return fail(x,e,"Numerical dependency references a foreign weight bundle");
            if(region.count)memcpy(c->keys,region.keys,(size_t)region.count*sizeof(uint32_t));
            c->serial=c->last_serial=region.serial;c->count=region.count;c->offset=0;
            c->queue=region.consumer_queue;c->state=CALL_REQUEST;
            c->prefetch=region.prefetch_next;c->current_stage=region.current_stage;c->next_stage=region.next_stage;
            x->info.regions[c->call.phase]=add(x->info.regions[c->call.phase],1);
            /* A table hint is considered only AFTER demand submission/pinning,
             * never before router dependencies or inside a numerical kernel. */
        }
        *changed=1;return LIE_OK;
    }
    if(c->state==CALL_REQUEST) {
        uint32_t remaining=c->count-c->offset;
        c->window=remaining>x->submit_limit?x->submit_limit:remaining;
        if(c->window) {
            lie_status rc=lie_expert_cache_request(x->cache,LIE_EXPERT_DEMAND,
                c->keys+c->offset,c->window,&c->weights,e);
            if(rc==LIE_RESOURCE_LIMIT) {
                lie_expert_cache_info pressure={0};
                if(lie_expert_cache_snapshot(x->cache,&pressure,e)!=LIE_OK)
                    return failed(x,e,"execution_weight_pressure_observation_failed");
                if(!pressure.requests_live && !pressure.reads_live && !pressure.copies_live)
                    return fail(x,e,"Expert admission refused idle bounded capacity");
                return LIE_OK; /* Actual retained work will signal readiness. */
            }
            if(rc!=LIE_OK)return failed(x,e,"execution_weight_admission_failed");
        }
        c->state=CALL_WEIGHTS;*changed=1;return LIE_OK;
    }
    if(c->state==CALL_WEIGHTS) {
        lie_expert_view view={0};uint32_t ready=1;
        if(c->weights.generation) {
            lie_status rc=lie_expert_cache_borrow(x->cache,c->weights,&ready,&view,e);
            if(rc!=LIE_OK)return failed(x,e,"execution_weight_borrow_failed");
        }
        if(!ready)return LIE_OK;
        /* Mark before invoking numerical code: even a failed enqueue may have
         * read operands and requires the same last-consumer fence/drain. */
        c->state=CALL_DEVICE;x->drained=0;
        lie_status submitted=x->api.submit(x->model,c->numerical,c->serial,c->offset,
            c->window,c->window?&view:NULL,e);
        lie_error fence_error={0};lie_status fenced=LIE_OK;
        if(c->weights.generation)fenced=lie_expert_cache_retire(x->cache,c->weights,c->queue,&fence_error);
        if(submitted!=LIE_OK)return failed(x,e,"numerical_window_submit_failed");
        if(fenced!=LIE_OK) {if(e)*e=fence_error;return failed(x,e,"numerical_operand_fence_failed");}
        x->info.windows[c->call.phase]=add(x->info.windows[c->call.phase],1);
        if(c->prefetch && !x->background.generation) {
            lie_expert_optional_outcome outcome=LIE_EXPERT_SKIP_EMPTY;
            lie_status hint=lie_expert_cache_prefetch_next(x->cache,c->current_stage,c->next_stage,
                &x->background,&outcome,e);
            if(hint!=LIE_OK)return failed(x,e,"core_prefetch_admission_failed");
        }
        *changed=1;return LIE_OK;
    }
    if(c->state==CALL_DEVICE) {
        uint32_t ready=0;lie_status rc=x->api.poll(x->model,c->numerical,c->serial,c->offset,&ready,e);
        if(rc!=LIE_OK || ready>1)return failed(x,e,"numerical_window_completion_failed");
        if(!ready)return LIE_OK;
        if(c->weights.generation) {
            lie_expert_ticket_info weights={0};
            rc=lie_expert_cache_ticket_snapshot(x->cache,c->weights,&weights,e);
            if(rc!=LIE_OK)return failed(x,e,"numerical_operand_retirement_invalid");
            if(weights.live)return LIE_OK;
            c->weights=(lie_expert_ticket){0};
        }
        rc=x->api.advance(x->model,c->numerical,c->serial,c->offset,c->window,e);
        if(c->cancelled && rc==LIE_CANCELLED) {
            c->state=CALL_RESULT;*changed=1;return LIE_OK;
        }
        if(rc!=LIE_OK)return failed(x,e,"numerical_window_advance_failed");
        c->offset+=c->window;c->state=c->offset==c->count?CALL_NEXT:CALL_REQUEST;
        *changed=1;return LIE_OK;
    }
    if(c->state==CALL_RESULT) {
        lie_region_result result={0};lie_status rc=LIE_OK;
        if(c->cancelled) {result.status=LIE_CANCELLED;result.rows=c->call.rows;}
        else rc=x->api.finish(x->model,c->numerical,&result,e);
        if(rc!=LIE_OK || result.rows!=c->call.rows ||
           (result.status!=LIE_OK && result.status!=LIE_CANCELLED))
            return failed(x,e,"numerical_call_completion_invalid");
        rc=release_call(x,c,done,&result,result.status,e);*out=result;*changed=1;return rc;
    }
    return fail(x,e,"Invalid common-core execution state");
}
lie_status lie_core_execution_snapshot(lie_core_execution *x,lie_core_execution_info *out,lie_error *e) {
    if(!x || !out)return error(e,LIE_INVALID,"Invalid core execution observation");
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    lie_core_execution_info info=x->info;info.cache_slots=x->slots;info.pinned=x->pinned;
    if(x->calls)for(uint32_t i=0;i<x->capacity;++i)info.active+=x->calls[i].state!=CALL_FREE;
    if(x->cache) {
        lie_status rc=lie_expert_cache_snapshot(x->cache,&info.cache,e);if(rc!=LIE_OK)return rc;
    }
    *out=info;return LIE_OK;
}
lie_status lie_core_execution_close(lie_core_execution **out,lie_error *e) {
    if(!out)return error(e,LIE_INVALID,"Missing core execution close destination");
    lie_core_execution *x=*out;if(!x)return LIE_OK;
    lie_status owned=check_owner(x,e);if(owned!=LIE_OK)return owned;
    x->stopping=1;
    if(x->calls)for(uint32_t i=0;i<x->capacity;++i)if(x->calls[i].state!=CALL_FREE)
        return error(e,LIE_RESOURCE_LIMIT,"Core execution still owns sequence/input loans");
    lie_status rc=unwind(x,e);if(rc!=LIE_OK)return rc;
    if(x->cache) {rc=lie_expert_cache_close(&x->cache,e);if(rc!=LIE_OK)return rc;}
    free(x->fixed);free(x->scratch);free(x->keys);free(x->calls);free(x);*out=NULL;return LIE_OK;
}
