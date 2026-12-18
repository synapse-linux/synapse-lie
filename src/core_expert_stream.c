/* SPDX-License-Identifier: MIT */
#include "core_expert_stream.h"
#include "worker_internal.h"
#include "lie/region_execution.h"
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

void lie_core_expert_stream_info_init(lie_core_expert_stream_info *out) {
    if(!out)return;
    *out=(lie_core_expert_stream_info){.abi_version=LIE_CORE_EXPERT_STREAM_INFO_ABI,
        .struct_bytes=sizeof(*out),.bundle_part_limit=LIE_EXPERT_CACHE_PARTS};
    lie_expert_stream_options_init(&out->options);
    const lie_expert_priority_rules *rules=lie_expert_priority_default();
    snprintf(out->owner,sizeof(out->owner),"%s","core");
    snprintf(out->priority,sizeof(out->priority),"%s",rules->name);
    out->priority_version=rules->version;
}
lie_status lie_core_expert_stream_snapshot(lie_core *core,lie_core_expert_stream_info *out,lie_error *e) {
    if(!core || !out || out->abi_version!=LIE_CORE_EXPERT_STREAM_INFO_ABI || out->struct_bytes!=sizeof(*out)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid core expert streaming observation");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&core->gate);*out=core->execution_info;
    out->options=core->options.expert_stream;out->requested=out->options.enabled!=0;
    out->available=out->available && core->info.state==LIE_READY && !atomic_load(&core->stop);
    pthread_mutex_unlock(&core->gate);return LIE_OK;
}
void lie_core_expert_stream_publish(lie_core *core) {
    if(!core->execution)return;
    lie_core_execution_info state={0};lie_error e={0};
    if(lie_core_execution_snapshot(core->execution,&state,&e)!=LIE_OK) {
        lie_worker_poison(core,&e);return;
    }
    pthread_mutex_lock(&core->gate);
    lie_core_expert_stream_publish_locked(core,&state);
    pthread_mutex_unlock(&core->gate);
}
void lie_core_expert_stream_publish_locked(lie_core *core,const lie_core_execution_info *state) {
    lie_core_expert_stream_info *out=&core->execution_info;
    out->available=core->info.state==LIE_READY && !atomic_load(&core->stop);
    out->cache_slots=state->cache_slots;out->pinned_slots=state->pinned;
    out->cache_bytes=state->cache_bytes;out->occupied_bytes=state->cache.slot_bytes;out->read_bytes=state->cache.read_bytes;
    out->transfer_bytes=state->cache.transfer_bytes;out->completed_loads=state->cache.completed_loads;
    out->evictions=state->cache.evictions;
    memcpy(out->calls_started,state->calls_started,sizeof(out->calls_started));
    memcpy(out->calls_finished,state->calls_finished,sizeof(out->calls_finished));
    memcpy(out->regions,state->regions,sizeof(out->regions));memcpy(out->windows,state->windows,sizeof(out->windows));
}
void lie_core_expert_stream_collect(lie_core *core) {
    if(!core->execution)return;
    lie_error e={0};
    pthread_mutex_lock(&core->gate);bool failed=core->info.state==LIE_FAILED;
    if(failed)snprintf(e.message,sizeof(e.message),"%s",core->info.error);
    pthread_mutex_unlock(&core->gate);
    lie_status rc=failed?lie_core_execution_abort(core->execution,e.message,&e):
        lie_core_execution_progress(core->execution,&e);
    if(rc!=LIE_OK) {
        lie_core_owner_view state=lie_core_owner_snapshot(core);
        if(!state.has_error)lie_worker_poison(core,&e);
    }
}
int lie_core_expert_stream_close(lie_core *core) {
    if(!core->execution)return 1;
    lie_core_expert_stream_publish(core);
    lie_error e={0};lie_status rc=lie_core_execution_close(&core->execution,&e);
    if(rc==LIE_RESOURCE_LIMIT)return 0;
    if(rc!=LIE_OK) {lie_worker_poison(core,&e);return 0;}
    pthread_mutex_lock(&core->gate);core->execution_info.available=false;pthread_mutex_unlock(&core->gate);
    return 1;
}
static lie_status startup_wait(lie_core *core,lie_error *e) {
    struct pollfd fds[3]={{core->wake,POLLIN,0},
        {lie_core_execution_io_fd(core->execution),POLLIN,0},
        {lie_core_execution_device_fd(core->execution),POLLIN,0}};
    int n;do {n=poll(fds,3,-1);}while(n<0 && errno==EINTR);
    if(n<0)return LIE_BACKEND_FAILED;
    for(unsigned i=0;i<3;++i)if(fds[i].revents&(POLLERR|POLLHUP|POLLNVAL)) {
        if(e)snprintf(e->message,sizeof(e->message),"Core startup readiness descriptor failed");
        return LIE_BACKEND_FAILED;
    }
    if(fds[0].revents&POLLIN) {
        uint64_t value;ssize_t bytes;do {bytes=read(core->wake,&value,sizeof(value));}while(bytes<0 && errno==EINTR);
        if(bytes!=(ssize_t)sizeof(value) && !(bytes<0 && errno==EAGAIN))return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
lie_status lie_core_expert_stream_open(lie_core *core,const lie_model_options *model,lie_error *e) {
    if(!core || !model || model->abi_version!=LIE_EXECUTOR_ABI || model->struct_bytes!=sizeof(*model))return LIE_INVALID;
    lie_status rc=lie_expert_stream_options_validate(&core->options.expert_stream,e);if(rc!=LIE_OK)return rc;
    if(!core->options.expert_stream.enabled || !core->path || !*core->path)return LIE_INVALID;
    if(core->steering_path || core->mtp_path || core->vision_path) {
        if(e)snprintf(e->message,sizeof(e->message),"NOT_IMPLEMENTED: core region execution combined with steering, MTP or vision");
        return LIE_UNSUPPORTED;
    }
    if(!lie_backend_region_execution_supported()) {
        if(e)snprintf(e->message,sizeof(e->message),"NOT_IMPLEMENTED: core-owned expert streaming requires a metadata-only load and region execution capability");
        return LIE_UNSUPPORTED;
    }
    lie_model_load_options load={.model=*model,.abi_version=LIE_MODEL_LOAD_ABI,
        .struct_bytes=sizeof(load),.core_managed_weights=1};
    load.model.struct_bytes=sizeof(load);
    rc=lie_backend_open_batch(core->path,&load.model,core->options.max_active,&core->model,e);
    if(rc!=LIE_OK)return rc;
    lie_region_api api={.abi_version=LIE_REGION_EXECUTION_ABI,.struct_bytes=sizeof(api),.ready_fd=-1};
    lie_region_resources resources={.abi_version=LIE_REGION_EXECUTION_ABI,.struct_bytes=sizeof(resources)};
    rc=lie_model_region_execution(core->model,&api,&resources,e);if(rc!=LIE_OK)return rc;
    if(api.ready_fd==core->wake || api.ready_fd==core->notice) {
        if(e)snprintf(e->message,sizeof(e->message),"Execution readiness must not alias a core control descriptor");
        return LIE_INVALID;
    }
    uint64_t reserve=(uint64_t)core->options.max_active*
        (LIE_CORE_INPUT_BYTES+(uint64_t)core->options.context*16u);
    /* AUTO observes host room at capture, after the model and cache arenas
     * have been charged. Only a fixed RAM budget is reserved here. */
    const uint64_t prefix_bytes=core->options.prefix_cache_bytes;
    if(prefix_bytes!=LIE_CACHE_RAM_AUTO) {
        if(prefix_bytes>UINT64_MAX-reserve)return LIE_RESOURCE_LIMIT;
        reserve+=prefix_bytes;
    }
    rc=lie_core_execution_create(core->model,&api,&resources,&core->options.expert_stream,
        core->options.max_active,reserve,&core->execution,e);
    if(rc!=LIE_OK)return rc;
    uint32_t ready=0;
    while(!ready) {
        uint32_t changed=0;
        rc=lie_core_execution_bootstrap(core->execution,atomic_load(&core->stop),&ready,&changed,e);
        if(rc!=LIE_OK)return rc;
        if(!ready && !changed) {rc=startup_wait(core,e);if(rc!=LIE_OK)return rc;}
    }
    if(!lie_core_preparation_clock_init(&core->prefill_clock))return LIE_RESOURCE_LIMIT;
    pthread_mutex_lock(&core->gate);
    core->throughput.prefill.scope=LIE_TIMING_PREPARED_PHASES;
    core->throughput.decode.scope=LIE_TIMING_PREPARED_PHASES;
    pthread_mutex_unlock(&core->gate);
    return LIE_OK;
}
