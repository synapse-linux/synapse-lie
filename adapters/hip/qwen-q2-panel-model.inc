// SPDX-License-Identifier: MIT
// Private original-model binding; C17 owns fit,publication and resource lifetime.
#if LIE_QWEN_Q2_WEIGHT_PANEL_MODEL_DIAGNOSTIC
#ifndef LIE_QWEN_Q2_PANEL_SHORT_DEFAULT
#define LIE_QWEN_Q2_PANEL_SHORT_DEFAULT 0
#endif
bool DeviceModel::LiePrepareQ2Panels(std::uint64_t session_bytes,
    std::uint32_t sessions,std::uint64_t deferred_scratch,bool vision,
    std::string* error) {
  if(lie_q2_panel_attempted_) {
    if(error)*error="Q2 panel model preparation was already attempted";
    return false;
  }
  lie_q2_panel_attempted_=true;
  const auto native=[](const char* reason) {
    std::fprintf(stderr,"LIE_Q2_PANEL_MODEL {\"state\":\"native\",\"reason\":\"%s\"}\n",reason);
    return true;
  };
  const char* setting=std::getenv("LIE_DIAG_Q2_WEIGHT_PANEL");
  lie_q2_panel_mode_=lie_qwen_q2_panel_model_mode_resolve(
      LIE_QWEN_Q2_PANEL_SHORT_DEFAULT!=0,setting);
  if(lie_q2_panel_mode_==LIE_QWEN_Q2_PANEL_MODEL_DISABLED)return native("disabled");
  if(has_mtp_||vision||layers_.size()!=48)return native("model_scope");
  if(lie_q2_panel_mode_==LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL&&sessions!=1)
    return native("concurrency_scope");
  for(const auto& layer:layers_) {
    const auto& w=layer.ffn_down_exps;
    lie_qwen_q2_panel_plan plan{};
    if(w.rows!=config_.hidden_size||
       !lie_qwen_q2_panel_model_source_plan(static_cast<std::uint32_t>(w.type),
        w.rows,w.cols,config_.expert_ff,w.experts,&plan))return native("source_shape");
  }
  hipDeviceProp_t properties{};
  if(hipGetDeviceProperties(&properties,0)!=hipSuccess) {
    if(error)*error="Cannot inspect Q2 panel device";
    return false;
  }
  if(std::strncmp(properties.gcnArchName,"gfx1151",7)!=0||
     (properties.gcnArchName[7]!='\0'&&properties.gcnArchName[7]!=':')||
     properties.warpSize!=32)return native("target");
  std::size_t free_bytes=0,total_bytes=0;
  if(hipMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess) {
    if(error)*error="Cannot inspect Q2 panel device memory";
    return false;
  }
  std::uint64_t host_total=0,host_available=0;std::uint32_t host_known=0;
  lie_error detail{};
  if(lie_memory_live_read_host(&host_total,&host_available,&host_known,&detail)!=LIE_OK) {
    if(error)*error=detail.message;
    return false;
  }
  if(!host_known)return native("host_memory_unknown");
  const lie_qwen_q2_panel_memory observation{free_bytes,host_total,host_available,
      session_bytes,deferred_scratch,48,sessions};
  lie_qwen_q2_panel_budget budget{};
  const auto fit=lie_qwen_q2_panel_budget_make(&observation,&budget,&detail);
  if(fit==LIE_RESOURCE_LIMIT)return native("memory_headroom");
  if(fit!=LIE_OK){if(error)*error=detail.message;return false;}
  if(!lie::hip_resources::Open(0,nullptr,&lie_q2_panel_pending_,error))return false;
  lie_qwen_q2_panel_options options{};
  options.abi_version=LIE_QWEN_Q2_PANEL_OWNER_ABI;
  options.struct_bytes=sizeof options;options.slots=48;
  options.generation=reinterpret_cast<std::uintptr_t>(this);
  options.mirror_budget=budget.mirror_bytes;
  auto status=lie_qwen_q2_panel_owner_open(resources_,&lie_q2_panel_pending_,
      &options,&lie_q2_panels_,&detail);
  if(status!=LIE_OK){if(error)*error=detail.message;return false;}
  const auto enqueue=+[](void*,const lie_qwen_q2_panel_source* s,void* mirror,
      const lie_qwen_q2_panel_plan* p,void* stream,lie_error* e)->lie_status {
    if(lie_qualify_q2_weight_panel_pack(s->source,s->source_bytes,mirror,
        p->mirror_bytes,p->experts,stream))return LIE_OK;
    if(e)std::snprintf(e->message,sizeof e->message,"Q2 panel model pack failed");
    return LIE_BACKEND_FAILED;
  };
  for(std::uint32_t slot=0;slot<48;++slot) {
    const auto& w=layers_[slot].ffn_down_exps;
    lie_qwen_q2_panel_plan plan{};
    lie_qwen_q2_panel_model_source_plan(static_cast<std::uint32_t>(w.type),
        w.rows,w.cols,config_.expert_ff,w.experts,&plan);
    const lie_qwen_q2_panel_source source{w.data,plan.source_bytes,
        static_cast<std::uint32_t>(w.type),w.experts,w.rows,plan.logical_k,options.generation};
    lie_qwen_q2_panel_view view{};
    status=lie_qwen_q2_panel_prepare(lie_q2_panels_,slot,&source,enqueue,nullptr,&view,&detail);
    if(status!=LIE_OK){if(error)*error=detail.message;return false;}
  }
  status=lie_qwen_q2_panel_seal(lie_q2_panels_,&detail);
  lie_qwen_q2_panel_info info{};
  if(status==LIE_OK)status=lie_qwen_q2_panel_inspect(lie_q2_panels_,&info,&detail);
  if(status!=LIE_OK){if(error)*error=detail.message;return false;}
  if(info.allocated_bytes>SIZE_MAX-bytes_) {
    if(error)*error="Q2 panel resident byte count overflows";
    return false;
  }
  lie_q2_panel_accounted_=static_cast<std::size_t>(info.allocated_bytes);
  bytes_+=lie_q2_panel_accounted_;
  std::fprintf(stderr,"LIE_Q2_PANEL_MODEL {\"state\":\"ready\",\"consumer\":\"%s\",\"slots\":%u,\"pack_calls\":%llu,\"mirror_bytes\":%llu,\"preparation_ns\":%llu,\"preparation_time_valid\":%s,\"future_session_bytes\":%llu,\"deferred_scratch_bytes\":%llu,\"reserve_bytes\":%llu,\"observed_available_bytes\":%llu}\n",
      lie_q2_panel_mode_==LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL?"short-prefill":
        LieQ2PanelConsume()?"panel":"native",info.ready_slots,
      static_cast<unsigned long long>(info.pack_calls),
      static_cast<unsigned long long>(info.allocated_bytes),
      static_cast<unsigned long long>(info.preparation_ns),
      info.preparation_time_valid?"true":"false",
      static_cast<unsigned long long>(budget.future_session_bytes),
      static_cast<unsigned long long>(budget.deferred_scratch),
      static_cast<unsigned long long>(budget.reserve_bytes),
      static_cast<unsigned long long>(budget.available_bytes));
  return true;
}
bool DeviceModel::LieCloseQ2Panels(std::string* error) {
  lie_error detail{};
  if(lie_q2_panels_) {
    const auto status=lie_qwen_q2_panel_close(&lie_q2_panels_,&detail);
    if(status!=LIE_OK){if(error)*error=detail.message;return false;}
    bytes_-=lie_q2_panel_accounted_;lie_q2_panel_accounted_=0;
  }
  return lie::hip_resources::Close(&lie_q2_panel_pending_,error);
}
#endif
