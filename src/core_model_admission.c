/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "throughput.h"
#include "work_clock.h"
#include "core_expert_stream.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Admit common-core services before opening the selected numerical composition. */
static lie_status open_model(lie_core *w, const lie_model_options *options,
                             lie_error *error) {
  if (w->options.expert_stream.enabled)
    return lie_core_expert_stream_open(w,options,error);
  if (w->steering_path)
    return lie_backend_open_steered(
        w->path, options, w->options.max_active, w->mtp_path,
        w->options.mtp_draft_tokens, w->vision_path, &w->steering_options,
        &w->model, error);
  if (w->mtp_path && w->vision_path)
    return lie_backend_open_mtp_vision(
        w->path, options, w->options.max_active, w->mtp_path,
        w->options.mtp_draft_tokens, w->vision_path, &w->model, error);
  if (w->vision_path)
    return lie_backend_open_vision(w->path, options, w->options.max_active,
                                   w->vision_path, &w->model, error);
  if (w->mtp_path)
    return lie_backend_open_mtp(w->path, options, w->options.max_active,
                                w->mtp_path, w->options.mtp_draft_tokens,
                                &w->model, error);
  return lie_backend_open_batch(w->path, options, w->options.max_active,
                                &w->model, error);
}

static lie_status validate_model_info(const lie_core *w,
                                      const lie_model_info *model,
                                      lie_error *error) {
  if (model->abi_version != LIE_EXECUTOR_ABI ||
      model->context_tokens < w->options.context || !model->vocab_tokens ||
      !model->native_batch_capacity || model->speculative_supported > 1) {
    snprintf(error->message, sizeof(error->message),
             "invalid admitted model capabilities");
    return LIE_BACKEND_FAILED;
  }
  return LIE_OK;
}

static lie_status admit_steering(lie_core *w, lie_steering_model_info *steering,
                                 bool cache_requested, lie_error *error) {
  if (!w->steering_path)
    return LIE_OK;
  lie_status rc = lie_model_steering_info(w->model, steering, error);
  if (rc != LIE_OK)
    return rc;
  uint64_t elements = (uint64_t)steering->bank.layers * steering->bank.width;
  if (steering->abi_version != LIE_STEERING_MODEL_ABI ||
      steering->struct_bytes != sizeof(*steering) || !steering->admitted ||
      steering->bank.abi_version != LIE_STEERING_ABI ||
      steering->bank.struct_bytes != sizeof(steering->bank) || !elements ||
      elements > UINT64_MAX / 4 || steering->bank.bytes != elements * 4 ||
      steering->bank.bytes > w->steering_options.vector_budget_bytes ||
      steering->defaults.abi_version != LIE_STEERING_POLICY_ABI ||
      steering->defaults.struct_bytes != sizeof(steering->defaults) ||
      steering->defaults.ffn != w->steering_options.defaults.ffn ||
      steering->defaults.attention != w->steering_options.defaults.attention) {
    snprintf(error->message, sizeof(error->message),
             "invalid admitted steering capabilities");
    return LIE_BACKEND_FAILED;
  }
  if (cache_requested && !steering->prefix_state_supported) {
    snprintf(error->message, sizeof(error->message),
             "admitted steering model has no complete prefix-state support; rebuild with state access or explicitly disable prefix caches");
    return LIE_UNSUPPORTED;
  }
  return LIE_OK;
}

static lie_status admit_mtp(lie_core *w, const lie_model_info *model,
                            lie_mtp_info *mtp, lie_error *error) {
  if (!w->mtp_path)
    return LIE_OK;
  lie_status rc = lie_model_mtp_info(w->model, mtp, error);
  if (rc != LIE_OK)
    return rc;
  if (!model->speculative_supported || mtp->abi_version != LIE_MTP_ABI ||
      mtp->struct_bytes != sizeof(*mtp) || !mtp->max_draft_tokens ||
      !mtp->max_output_tokens || mtp->max_output_tokens > LIE_MTP_MAX_OUTPUT) {
    snprintf(error->message, sizeof(error->message),
             "invalid admitted MTP capabilities");
    return LIE_BACKEND_FAILED;
  }
  return LIE_OK;
}

static lie_status admit_vision(lie_core *w, lie_vision_info *vision,
                               bool cache_requested, lie_error *error) {
  if (!w->vision_path)
    return LIE_OK;
  lie_status rc = lie_model_vision_info(w->model, vision, error);
  if (rc != LIE_OK)
    return rc;
  if (vision->abi_version != LIE_VISION_ABI ||
      vision->struct_bytes != sizeof(*vision) || !vision->max_images ||
      vision->max_images > LIE_VISION_MAX_IMAGES || !vision->max_pixels ||
      vision->max_pixels > LIE_VISION_MAX_PIXELS ||
      !vision->max_encoded_bytes ||
      vision->max_encoded_bytes > LIE_VISION_MAX_BYTES ||
      !(vision->format_mask & 6u)) {
    snprintf(error->message, sizeof(error->message),
             "invalid admitted vision capabilities");
    return LIE_BACKEND_FAILED;
  }
  if (cache_requested && !vision->prefix_state_supported) {
    snprintf(error->message, sizeof(error->message),
             "admitted vision model has no complete prefix-state support (semantic prefix state); rebuild with image state access or explicitly disable prefix caches");
    return LIE_UNSUPPORTED;
  }
  return LIE_OK;
}

static lie_status admit_prefix_state(lie_core *w, const lie_mtp_info *mtp,
                                     bool cache_requested, bool provider_support,
                                     lie_error *error) {
  if (!cache_requested)
    return LIE_OK;
  if (!provider_support) {
    snprintf(error->message, sizeof(error->message),
             "provider has no component-state support; rebuild with state access or explicitly disable prefix caches");
    return LIE_UNSUPPORTED;
  }
  if (w->mtp_path && !mtp->prefix_state_supported) {
    snprintf(error->message, sizeof(error->message),
             "admitted MTP model has no complete prefix-state support; rebuild with predictor state access or explicitly disable prefix caches");
    return LIE_UNSUPPORTED;
  }
  return LIE_OK;
}

/* The sole owner opens, validates and publishes the admitted model once. */
void lie_core_model_admit(lie_core *w, lie_error *error_out) {
  lie_error error = {0};
  lie_reasoning_format format;
  lie_reasoning_format_init(&format);
  lie_model_options options = {LIE_EXECUTOR_ABI, sizeof(options),
                               w->options.context, w->prefill.capacity_tokens,
                               w->options.rope_profile};
  lie_model_info model = {0};
  lie_mtp_info mtp = {.abi_version = LIE_MTP_ABI,
                      .struct_bytes = sizeof(mtp)};
  lie_kernel_plan_info kernel_plan;
  lie_kernel_plan_info_init(&kernel_plan);
  lie_vision_info vision = {.abi_version = LIE_VISION_ABI,
                            .struct_bytes = sizeof(vision)};
  lie_steering_model_info steering = {
      .abi_version = LIE_STEERING_MODEL_ABI,
      .struct_bytes = sizeof(steering)};
  steering.bank.abi_version = LIE_STEERING_ABI;
  steering.bank.struct_bytes = sizeof(steering.bank);
  lie_steering_settings_init(&steering.defaults, false);
  bool provider_prefix_state = lie_backend_prefix_state_supported() != 0;
  steering.prefix_state_supported = provider_prefix_state;
  bool cache_auto=w->options.prefix_cache_bytes==LIE_CACHE_RAM_AUTO;
  bool cache_requested =
      (w->options.prefix_cache_bytes&&!cache_auto)||w->options.ssd.directory;

  lie_status rc = open_model(w, &options, &error);
  if (rc == LIE_OK)
    rc = lie_model_get_info(w->model, &model, &error);
  if (rc == LIE_OK)
    rc = validate_model_info(w, &model, &error);
  if (rc == LIE_OK) {
    lie_preparation_api api = {.abi_version = LIE_PREPARATION_ABI,
                               .struct_bytes = sizeof(api), .ready_fd = -1};
    lie_status available = lie_model_preparation(w->model, &api, &error);
    if (available == LIE_OK) {
      if (api.abi_version != LIE_PREPARATION_ABI ||
          api.struct_bytes != sizeof(api) || api.ready_fd < 0 ||
          !api.submit || !api.ready || !api.bind || !api.release ||
          !api.progress || !lie_core_preparation_clock_init(&w->prefill_clock)) {
        rc = LIE_BACKEND_FAILED;
        snprintf(error.message, sizeof(error.message),
                 "invalid preparation capability");
      } else {
        w->preparation = api;
        pthread_mutex_lock(&w->gate);
        w->throughput.prefill.scope = LIE_TIMING_PREPARED_PHASES;
        pthread_mutex_unlock(&w->gate);
      }
    } else if (available != LIE_UNSUPPORTED) {
      rc = available;
    }
  }
  if (rc == LIE_OK)
    rc = lie_model_kernel_plan_snapshot(w->model, &kernel_plan, &error);
  if (rc == LIE_OK)
    rc = lie_core_validate_kernel_plan(&kernel_plan, &error);
  if (rc == LIE_OK) {
    lie_error format_error = {0};
    lie_status format_rc = lie_model_get_reasoning_format(w->model, &format, &format_error);
    if (format_rc == LIE_UNSUPPORTED)
      lie_reasoning_format_init(&format);
    else if (format_rc != LIE_OK) {
      rc = format_rc;
      error = format_error;
    } else if (!lie_reasoning_format_valid(&format)) {
      rc = LIE_BACKEND_FAILED;
      snprintf(error.message, sizeof(error.message), "invalid model reasoning format");
    }
  }
  if (rc == LIE_OK &&
      model.prefill_capacity <
          (w->prefill.capacity_tokens < model.context_tokens
               ? w->prefill.capacity_tokens
               : model.context_tokens)) {
    rc = LIE_UNSUPPORTED;
    snprintf(error.message, sizeof(error.message),
             "provider did not reserve the requested prefill capacity");
  }
  if (rc == LIE_OK)
    lie_worker_publish_attention_dispatch(w);
  if (rc == LIE_OK)
    rc = admit_steering(w, &steering, cache_requested, &error);
  if (rc == LIE_OK)
    rc = admit_mtp(w, &model, &mtp, &error);
  if (rc == LIE_OK)
    rc = admit_vision(w, &vision, cache_requested, &error);
  if(rc==LIE_OK&&cache_auto){
    bool supported=provider_prefix_state&&
        (!w->mtp_path||mtp.prefix_state_supported)&&
        (!w->vision_path||vision.prefix_state_supported)&&
        (!w->steering_path||steering.prefix_state_supported);
    if(supported)cache_requested=true;
    else{
      w->options.prefix_cache_bytes=0;
      lie_prefix_cache_auto_unsupported(&w->cache);
    }
  }
  if (rc == LIE_OK)
    rc = admit_prefix_state(w, &mtp, cache_requested, provider_prefix_state,
                            &error);
  if (rc == LIE_OK && w->options.ssd.directory) {
    lie_state_identity identity;
    uint64_t domain = 0;
    rc = lie_model_state_identity(w->model, &identity, &domain, &error);
    if (rc == LIE_OK && !atomic_load(&w->stop))
      rc = lie_store_open(&w->options.ssd, &identity, domain, &w->store,
                          &error);
  }

  lie_store_info initial_store;
  lie_store_snapshot(w->store, &initial_store);
  /* Sample the owner outside the gate. Publish its initial budgets and
   * readiness in the same critical section, before clients may submit. */
  lie_core_execution_info initial_stream = {0};
  if (rc == LIE_OK && w->execution)
    rc = lie_core_execution_snapshot(w->execution, &initial_stream, &error);

  pthread_mutex_lock(&w->gate);
  w->info.model = model;
  w->info.mtp = mtp;
  w->info.vision = vision;
  w->reasoning_format = format;
  if (rc == LIE_OK)
    w->kernel_plan = kernel_plan;
  w->steering_info = steering;
  w->info.ssd = initial_store;
  w->info.cache = w->cache.info;
  w->info.state = atomic_load(&w->stop)
                      ? LIE_STOPPING
                      : rc == LIE_OK ? LIE_READY : LIE_FAILED;
  if (rc != LIE_OK)
    snprintf(w->info.error, sizeof(w->info.error), "%s", error.message);
  if (rc == LIE_OK && w->execution)
    lie_core_expert_stream_publish_locked(w, &initial_stream);
  pthread_mutex_unlock(&w->gate);
  lie_worker_signal_fd(w->notice);
  *error_out = error;
}
