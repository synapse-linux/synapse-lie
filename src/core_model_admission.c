/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "throughput.h"
#include "work_clock.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Sole owner thread: open, validate and publish the admitted model once. */
void lie_core_model_admit(lie_core *w, lie_error *error_out) {
    lie_error error={0};
    lie_reasoning_format format;lie_reasoning_format_init(&format);
    lie_model_options options={LIE_EXECUTOR_ABI,sizeof(options),w->options.context,w->prefill.capacity_tokens,w->options.rope_profile};
    lie_model_info model={0};lie_mtp_info mtp={.abi_version=LIE_MTP_ABI,.struct_bytes=sizeof(mtp)};
    lie_kernel_plan_info kernel_plan;lie_kernel_plan_info_init(&kernel_plan);
    lie_vision_info vision={.abi_version=LIE_VISION_ABI,.struct_bytes=sizeof(vision)};
    lie_steering_model_info steering={.abi_version=LIE_STEERING_MODEL_ABI,.struct_bytes=sizeof(steering)};
    steering.bank.abi_version=LIE_STEERING_ABI;steering.bank.struct_bytes=sizeof(steering.bank);
    lie_steering_settings_init(&steering.defaults,false);
    steering.prefix_state_supported=lie_backend_prefix_state_supported()!=0;
    lie_status rc=w->steering_path?
        lie_backend_open_steered(w->path,&options,w->options.max_active,w->mtp_path,w->options.mtp_draft_tokens,w->vision_path,&w->steering_options,&w->model,&error):
        w->mtp_path&&w->vision_path?
        lie_backend_open_mtp_vision(w->path,&options,w->options.max_active,w->mtp_path,w->options.mtp_draft_tokens,w->vision_path,&w->model,&error):
        w->vision_path?lie_backend_open_vision(w->path,&options,w->options.max_active,w->vision_path,&w->model,&error):
        w->mtp_path?lie_backend_open_mtp(w->path,&options,w->options.max_active,w->mtp_path,w->options.mtp_draft_tokens,&w->model,&error):
        lie_backend_open_batch(w->path,&options,w->options.max_active,&w->model,&error);
    if (rc==LIE_OK) rc=lie_model_get_info(w->model,&model,&error);
    if (rc==LIE_OK) rc=lie_model_kernel_plan_snapshot(w->model,&kernel_plan,&error);
    if(rc==LIE_OK && (kernel_plan.abi_version!=LIE_KERNEL_PLAN_ABI ||
       kernel_plan.struct_bytes!=sizeof(kernel_plan) ||
       kernel_plan.count>LIE_KERNEL_PLAN_MAX_ENTRIES ||
       (kernel_plan.supported && (!kernel_plan.count || !kernel_plan.fingerprint ||
        !memchr(kernel_plan.provider,0,sizeof(kernel_plan.provider)))) ||
       (!kernel_plan.supported && (kernel_plan.count || kernel_plan.fingerprint)))){
        rc=LIE_BACKEND_FAILED;
        snprintf(error.message,sizeof(error.message),"invalid admitted kernel selection plan");
    }
    if(rc==LIE_OK && kernel_plan.supported)
        for(uint32_t i=0;i<kernel_plan.count;++i)
            if(!memchr(kernel_plan.entries[i].name,0,
                       sizeof(kernel_plan.entries[i].name))){
                rc=LIE_BACKEND_FAILED;
                snprintf(error.message,sizeof(error.message),
                    "invalid admitted kernel selection name");
                break;
            }
    if (rc==LIE_OK) {
        lie_preparation_api api={.abi_version=LIE_PREPARATION_ABI,.struct_bytes=sizeof(api),.ready_fd=-1};
        lie_status prepared=lie_model_preparation(w->model,&api,&error);
        if (prepared==LIE_OK) {
            if (api.abi_version!=LIE_PREPARATION_ABI || api.struct_bytes!=sizeof(api) ||
                api.ready_fd<0 || !api.submit || !api.ready || !api.bind || !api.release ||
                !api.progress || !lie_core_preparation_clock_init(&w->prefill_clock)) {
                rc=LIE_BACKEND_FAILED;
                snprintf(error.message,sizeof(error.message),"invalid preparation capability");
            } else {
                w->preparation=api;
                pthread_mutex_lock(&w->gate);
                w->throughput.prefill.scope=LIE_TIMING_PREPARED_PHASES;
                pthread_mutex_unlock(&w->gate);
            }
        } else if (prepared!=LIE_UNSUPPORTED) rc=prepared;
    }
    if (rc==LIE_OK) {
        lie_error format_error={0};
        lie_status format_rc=lie_model_get_reasoning_format(w->model,&format,&format_error);
        if(format_rc==LIE_UNSUPPORTED)lie_reasoning_format_init(&format);
        else if(format_rc!=LIE_OK){rc=format_rc;error=format_error;}
        else if(!lie_reasoning_format_valid(&format)){
            rc=LIE_BACKEND_FAILED;
            snprintf(error.message,sizeof(error.message),"invalid model reasoning format");
        }
    }
    if (rc==LIE_OK && model.prefill_capacity <
        (w->prefill.capacity_tokens < model.context_tokens ?
         w->prefill.capacity_tokens : model.context_tokens)) {
        rc=LIE_UNSUPPORTED;
        snprintf(error.message,sizeof(error.message),"provider did not reserve the requested prefill capacity");
    }
    if (rc==LIE_OK) lie_worker_publish_attention_dispatch(w);
    if(rc==LIE_OK&&w->steering_path){
        rc=lie_model_steering_info(w->model,&steering,&error);
        uint64_t elements=(uint64_t)steering.bank.layers*steering.bank.width;
        if(rc==LIE_OK&&(steering.abi_version!=LIE_STEERING_MODEL_ABI||steering.struct_bytes!=sizeof(steering)||
           !steering.admitted||steering.bank.abi_version!=LIE_STEERING_ABI||steering.bank.struct_bytes!=sizeof(steering.bank)||
           !elements||elements>UINT64_MAX/4||steering.bank.bytes!=elements*4||
           steering.bank.bytes>w->steering_options.vector_budget_bytes||
           steering.defaults.abi_version!=LIE_STEERING_POLICY_ABI||steering.defaults.struct_bytes!=sizeof(steering.defaults)||
           steering.defaults.ffn!=w->steering_options.defaults.ffn||steering.defaults.attention!=w->steering_options.defaults.attention)){
            rc=LIE_BACKEND_FAILED;snprintf(error.message,sizeof(error.message),"invalid admitted steering capabilities");}
    }
    if(rc==LIE_OK&&w->steering_path&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!steering.prefix_state_supported){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"admitted steering model has no complete prefix-state support; rebuild with state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&w->mtp_path){
        rc=lie_model_mtp_info(w->model,&mtp,&error);
        if(rc==LIE_OK&&(!model.speculative_supported||mtp.abi_version!=LIE_MTP_ABI||mtp.struct_bytes!=sizeof(mtp)||
           !mtp.max_draft_tokens||!mtp.max_output_tokens||mtp.max_output_tokens>LIE_MTP_MAX_OUTPUT)){
            rc=LIE_BACKEND_FAILED;snprintf(error.message,sizeof(error.message),"invalid admitted MTP capabilities");}
    }
    if(rc==LIE_OK&&w->vision_path){
        rc=lie_model_vision_info(w->model,&vision,&error);
        if(rc==LIE_OK&&(vision.abi_version!=LIE_VISION_ABI||vision.struct_bytes!=sizeof(vision)||
           !vision.max_images||vision.max_images>LIE_VISION_MAX_IMAGES||!vision.max_pixels||
           vision.max_pixels>LIE_VISION_MAX_PIXELS||!vision.max_encoded_bytes||
           vision.max_encoded_bytes>LIE_VISION_MAX_BYTES||!(vision.format_mask&6u))){
            rc=LIE_BACKEND_FAILED;snprintf(error.message,sizeof(error.message),"invalid admitted vision capabilities");}
    }
    if(rc==LIE_OK&&w->vision_path&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!vision.prefix_state_supported){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"admitted vision model has no complete prefix-state support (semantic prefix state); rebuild with image state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!lie_backend_prefix_state_supported()){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"provider has no component-state support; rebuild with state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&w->mtp_path&&(w->options.prefix_cache_bytes||w->options.ssd.directory)&&!mtp.prefix_state_supported){
        rc=LIE_UNSUPPORTED;snprintf(error.message,sizeof(error.message),"admitted MTP model has no complete prefix-state support; rebuild with predictor state access or explicitly disable prefix caches");
    }
    if(rc==LIE_OK&&w->options.ssd.directory){
        lie_state_identity identity;uint64_t domain=0;
        rc=lie_model_state_identity(w->model,&identity,&domain,&error);
        if(rc==LIE_OK&&!atomic_load(&w->stop))rc=lie_store_open(&w->options.ssd,&identity,domain,&w->store,&error);
    }
    lie_store_info initial_store;lie_store_snapshot(w->store,&initial_store);
    pthread_mutex_lock(&w->gate);
    w->info.model=model;w->info.mtp=mtp;w->info.vision=vision;
    w->reasoning_format=format;
    if(rc==LIE_OK)w->kernel_plan=kernel_plan;
    w->steering_info=steering;
    w->info.ssd=initial_store;
    w->info.state=atomic_load(&w->stop)?LIE_STOPPING:rc==LIE_OK?LIE_READY:LIE_FAILED;
    if (rc!=LIE_OK) snprintf(w->info.error,sizeof(w->info.error),"%s",error.message);
    pthread_mutex_unlock(&w->gate); lie_worker_signal_fd(w->notice);
    *error_out=error;
}
