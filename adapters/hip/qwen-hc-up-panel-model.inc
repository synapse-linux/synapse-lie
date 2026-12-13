// SPDX-License-Identifier: MIT
// Qualified lossless panel delivery. C17 owns selection, memory and lifetime.
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
bool DeviceModel::LiePrepareHcUpPanels(std::uint64_t session_bytes,
    std::uint32_t sessions,std::uint64_t deferred_scratch,bool vision,
    bool allow_mtp_target_panels,std::string* error) {
  if(lie_hc_panel_attempted_) {
    if(error)*error="HC panel preparation was already attempted";
    return false;
  }
  lie_hc_panel_attempted_=true;
  lie_error detail{};
  const char* setting=nullptr;
#if LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC
  setting=std::getenv("LIE_DIAG_HC_UP_PANEL");
#endif
  if(lie_qwen_hc_up_panel_mode_resolve(LIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT,
      LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC,setting,&lie_hc_panel_mode_,&detail)!=LIE_OK) {
    if(error)*error=detail.message;
    return false;
  }
  const auto native=[](const char* reason) {
    std::fprintf(stderr,"LIE_HC_UP_PANEL_MODEL {\"state\":\"native\",\"reason\":\"%s\"}\n",reason);
    return true;
  };
  if(lie_hc_panel_mode_==LIE_QWEN_HC_UP_PANEL_DISABLED)return native("disabled");
  if((has_mtp_&&!allow_mtp_target_panels)||vision||layers_.size()!=48||config_.hidden_size!=2560||
     config_.hc_count!=4||config_.hc_low_rank!=320)return native("model_scope");
  const auto generation=static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(this));
  std::uint32_t count=0;
  // Inspect every actual tensor first. No allocation or inferred 96-tensor fit.
  for(const auto& layer:layers_)for(const auto* mixer:{&layer.hc_attn,&layer.hc_ffn}) {
    const auto& w=mixer->up;
    const std::size_t bytes=LIE_HC_UP_PANEL_BYTES;
    lie_gpu_weight_mirror_source source{};
    if(!lie_qwen_hc_up_panel_source_plan(static_cast<std::uint32_t>(w.type),
        static_cast<std::uint32_t>(w.lie_source_type),w.rows,w.cols,w.experts,
        w.data,bytes,generation,&source))return native("original_tensor_shape");
    ++count;
  }
  hipDeviceProp_t properties{};
  if(hipGetDeviceProperties(&properties,0)!=hipSuccess) {
    if(error)*error="Cannot inspect HC panel device";
    return false;
  }
  if(std::strncmp(properties.gcnArchName,"gfx1151",7)!=0||
     (properties.gcnArchName[7]&&properties.gcnArchName[7]!=':')||properties.warpSize!=32)
    return native("target");
  std::size_t free_bytes=0,total_bytes=0;
  if(hipMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess) {
    if(error)*error="Cannot inspect HC panel device memory";
    return false;
  }
  std::uint64_t host_total=0,host_available=0;std::uint32_t known=0;
  if(lie_memory_live_read_host(&host_total,&host_available,&known,&detail)!=LIE_OK) {
    if(error)*error=detail.message;
    return false;
  }
  if(!known)return native("host_memory_unknown");
  const lie_gpu_weight_mirror_memory memory{free_bytes,host_total,host_available,
      session_bytes,deferred_scratch,std::uint64_t(count)*LIE_HC_UP_PANEL_BYTES,sessions};
  lie_gpu_weight_mirror_budget budget{};
  const auto fit=lie_qwen_hc_up_panel_budget_make(&memory,count,&budget,&detail);
  if(fit==LIE_RESOURCE_LIMIT)return native("memory_headroom");
  if(fit!=LIE_OK){if(error)*error=detail.message;return false;}
  // Both arms load the same complete native/private consumer images before
  // timing or capture. This query enqueues no numerical operation.
  for(unsigned kind=0;kind<2;++kind)for(unsigned variant=0;
      variant<=(kind==LIE_HCP_DEFERRED ? LIE_HCP_SSM_PANEL : LIE_HCP_RESIDENT);++variant) {
    hipFuncAttributes attributes{};
    if(hipFuncGetAttributes(&attributes,lie_qualify_hcp_function(kind,variant))!=hipSuccess) {
      if(error)*error="Cannot bind HC panel consumer image";
      return false;
    }
  }
  hipFuncAttributes pack_attributes{};
  if(hipFuncGetAttributes(&pack_attributes,lie_qualify_hcp_pack_function())!=hipSuccess) {
    if(error)*error="Cannot bind HC panel preparation image";
    return false;
  }
  if(!lie::hip_resources::Open(0,nullptr,&lie_hc_panel_pending_,error))return false;
  lie_gpu_weight_mirror_options options{};
  options.abi_version=LIE_GPU_WEIGHT_MIRROR_OWNER_ABI;
  options.struct_bytes=sizeof options;options.slots=count;
  options.generation=generation;options.mirror_budget=budget.mirror_bytes;
  auto status=lie_gpu_weight_mirror_owner_open(resources_,&lie_hc_panel_pending_,
      &options,&lie_hc_panels_,&detail);
  if(status!=LIE_OK){if(error)*error=detail.message;return false;}
  const auto enqueue=+[](void*,const lie_gpu_weight_mirror_source* s,void* mirror,
      void* stream,lie_error* e)->lie_status {
    const lie_hcp_pack binding{{const_cast<void*>(s->source),s->source_bytes},
      {mirror,s->mirror_bytes}};
    if(lie_qualify_hcp_pack(&binding,stream))return LIE_OK;
    if(e)std::snprintf(e->message,sizeof e->message,"HC panel GPU preparation failed");
    return LIE_BACKEND_FAILED;
  };
  std::uint32_t slot=0;
  for(auto& layer:layers_)for(auto* mixer:{&layer.hc_attn,&layer.hc_ffn}) {
    const auto& w=mixer->up;lie_gpu_weight_mirror_source source{};
    if(!lie_qwen_hc_up_panel_source_plan(static_cast<std::uint32_t>(w.type),
        static_cast<std::uint32_t>(w.lie_source_type),w.rows,w.cols,w.experts,
        w.data,LIE_HC_UP_PANEL_BYTES,generation,&source)) {
      if(error)*error="HC panel source changed during preparation";
      return false;
    }
    lie_gpu_weight_mirror_view view{};
    status=lie_gpu_weight_mirror_prepare(lie_hc_panels_,slot,&source,enqueue,nullptr,&view,&detail);
    if(status!=LIE_OK){if(error)*error=detail.message;return false;}
    ++slot;
  }
  status=lie_gpu_weight_mirror_seal(lie_hc_panels_,&detail);
  lie_gpu_weight_mirror_info info{};
  if(status==LIE_OK)status=lie_gpu_weight_mirror_inspect(lie_hc_panels_,&info,&detail);
  if(status!=LIE_OK){if(error)*error=detail.message;return false;}
  if(info.allocated_bytes>SIZE_MAX-bytes_) {
    if(error)*error="HC panel resident byte count overflows";
    return false;
  }
  lie_hc_panel_accounted_=static_cast<std::size_t>(info.allocated_bytes);
  bytes_+=lie_hc_panel_accounted_;
  std::fprintf(stderr,"LIE_HC_UP_PANEL_MODEL {\"state\":\"ready\",\"consumer\":\"%s\",\"slots\":%u,\"pack_calls\":%llu,\"mirror_bytes\":%llu,\"preparation_ns\":%llu,\"preparation_time_valid\":%s,\"future_session_bytes\":%llu,\"deferred_scratch_bytes\":%llu,\"reserve_bytes\":%llu,\"observed_available_bytes\":%llu}\n",
      lie_hc_panel_mode_==LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL?"panel":"native",info.ready_slots,
      static_cast<unsigned long long>(info.pack_calls),static_cast<unsigned long long>(info.allocated_bytes),
      static_cast<unsigned long long>(info.preparation_ns),info.preparation_time_valid?"true":"false",
      static_cast<unsigned long long>(budget.future_session_bytes),static_cast<unsigned long long>(budget.deferred_scratch),
      static_cast<unsigned long long>(budget.reserve_bytes),static_cast<unsigned long long>(budget.available_bytes));
  return true;
}
bool DeviceModel::LieCloseHcUpPanels(std::string* error) {
  lie_error detail{};
  if(lie_hc_panels_) {
    if(lie_gpu_weight_mirror_close(&lie_hc_panels_,&detail)!=LIE_OK) {
      if(error)*error=detail.message;
      return false;
    }
    bytes_-=lie_hc_panel_accounted_;lie_hc_panel_accounted_=0;
  }
  return lie::hip_resources::Close(&lie_hc_panel_pending_,error);
}
#endif
