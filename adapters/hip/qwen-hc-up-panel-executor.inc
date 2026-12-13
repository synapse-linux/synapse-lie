// SPDX-License-Identifier: MIT
// No forward allocation, packing, device query or new CPU model computation.
#if LIE_QWEN_HC_UP_PANEL_MODEL_ENABLED
bool Executor::LieBindHcUpPanels(std::string* error) {
  auto* owner=model_->LieHcUpPanelOwner();
  if(!owner)return true;
  lie_error detail{};
  if(lie_gpu_weight_mirror_acquire(owner,&lie_hc_panel_borrow_,&detail)!=LIE_OK) {
    if(error)*error=detail.message;
    return false;
  }
  return true;
}
bool Executor::LieDropHcUpPanels(std::string* error) {
  if(!lie_hc_panel_borrow_.owner)return true;
  lie_error detail{};
  if(lie_gpu_weight_mirror_drop(model_->LieHcUpPanelOwner(),&lie_hc_panel_borrow_,&detail)!=LIE_OK) {
    if(error)*error=detail.message;
    return false;
  }
  return true;
}
bool Executor::LieHcUpPanelMix(const DeviceMixer& m,const lie_qwen_hqv_binding* view,
    const float* residual,float* mixed,float* inject,std::uint32_t rows,
    bool ordinary,bool fused_inject,const float* scales,const float* gamma,
    bool* handled,std::string* error,bool ssm_panel) const {
  *handled=false;
  if(!ordinary||rows!=2048||model_->LieHcUpPanelMode()!=LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL||
     !lie_hc_panel_borrow_.owner)return true;
  const unsigned kind=view?LIE_HCP_VIEW:LIE_HCP_DEFERRED;
  lie_gpu_weight_mirror_view weights{};lie_error detail{};
  const auto status=lie_qwen_hc_up_panel_lookup(model_->LieHcUpPanelOwner(),
      &lie_hc_panel_borrow_,UINT32_MAX,m.up.data,rows,kind,ordinary,true,&weights,&detail);
  if(status==LIE_UNSUPPORTED)return true;
  if(status!=LIE_OK){if(error)*error=detail.message;return false;}
  lie_hcp_binding b{};b.rows=rows;b.kind=kind;
  const auto span=[&](unsigned role,const void* p,std::size_t n) {
    b.span[role]={const_cast<void*>(p),n};
  };
  span(LIE_HCP_ORIGINAL,weights.source,weights.source_bytes);
  span(LIE_HCP_PACKED,weights.mirror,weights.mirror_bytes);
  if(view) {
    if(!lie_qwen_hqv_valid(view)||view->rows!=rows||
       view->span[LIE_QWEN_HQV_UP_W].data!=m.up.data) {
      if(error)*error="HC panel normalized-view identity differs";
      return false;
    }
    const unsigned roles[][2]={{LIE_HCP_LOW,LIE_QWEN_HQV_LOW_HALF},
      {LIE_HCP_RES,LIE_QWEN_HQV_RES},{LIE_HCP_SCALES,LIE_QWEN_HQV_SCALES},
      {LIE_HCP_GAMMA,LIE_QWEN_HQV_GAMMA},{LIE_HCP_MIX,LIE_QWEN_HQV_MIX},
      {LIE_HCP_HALF,LIE_QWEN_HQV_MIX_HALF},{LIE_HCP_Q8,LIE_QWEN_HQV_Q8}};
    for(const auto& pair:roles) {
      const auto& s=view->span[pair[1]];span(pair[0],s.data,s.bytes);
    }
  } else {
    const std::size_t n=rows;
    span(LIE_HCP_LOW,s_.hc_gate,n*320*2);span(LIE_HCP_RES,residual,n*10240*4);
    span(LIE_HCP_SCALES,scales,n*4*4);span(LIE_HCP_GAMMA,gamma,10240*4);
    span(LIE_HCP_MIX,mixed,n*2560*4);span(LIE_HCP_HALF,s_.x_half,n*2560*2);
    b.inject=fused_inject;
    if(b.inject) {
      span(LIE_HCP_INJECT_W,m.inject.f32(),4*10240*4);
      span(LIE_HCP_INJECT,inject,n*12*4);
    }
  }
  // No native retry after a private enqueue or a failed binding contract.
  *handled=true;
  if(!lie_qualify_hcp_submit(&b,ssm_panel ? LIE_HCP_SSM_PANEL : LIE_HCP_RESIDENT,stream_)) {
    if(error)*error="HC panel complete consumer failed";
    return false;
  }
  return true;
}
#endif
