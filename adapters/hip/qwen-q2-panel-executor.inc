// SPDX-License-Identifier: MIT
// One shared original caller; no preparation/environment read during forward.
#if LIE_QWEN_Q2_WEIGHT_PANEL_MODEL_DIAGNOSTIC
bool Executor::LieBindQ2Panels(std::string* error) {
  auto* owner=model_->LieQ2PanelOwner();
  if(!owner)return true;
  lie_error detail{};
  const auto status=lie_qwen_q2_panel_acquire(owner,&lie_q2_panel_borrow_,&detail);
  if(status!=LIE_OK&&error)*error=detail.message;
  return status==LIE_OK;
}
bool Executor::LieDropQ2Panels(std::string* error) {
  if(!lie_q2_panel_borrow_.ticket)return true;
  lie_error detail{};
  const auto status=lie_qwen_q2_panel_drop(model_->LieQ2PanelOwner(),
      &lie_q2_panel_borrow_,&detail);
  if(status!=LIE_OK&&error)*error=detail.message;
  return status==LIE_OK;
}
bool Executor::LieQ2PanelDown(const DeviceLayer& l,bool compact,
    const __half* scaled,const float* inverse,std::uint32_t rows,
    const lie_qwen_iq2_prefill_scope* scope,std::string* error) const {
  const auto& c=config();
  if(compact&&lie_q2_panel_borrow_.ticket&&scope&&scope->chunk_tokens==rows&&
     lie_qwen_q2_panel_model_context_allowed(model_->LieQ2PanelMode(),
        scope->prefix_tokens,rows,scope->context_capacity,scope->ordinary_prefill)) {
    const auto& layers=model_->layers();
    const auto layer=std::find_if(layers.begin(),layers.end(),
        [&](const auto& item){return &item==&l;});
    if(layer!=layers.end()) {
      const lie_qwen_routed_request request{LIE_QWEN_ROUTED_Q2_SCALED_HALF,
          static_cast<std::uint32_t>(l.ffn_down_exps.type),route_.tile_rows,
          route_.down_tiles,c.hidden_size,c.expert_ff,false};
      const lie_qwen_routed_bindings binding{l.ffn_down_exps.data,nullptr,
          scaled,inverse,nullptr,s_.routed_tiles,s_.routed_bounds,s_.rows_slot,
          s_.rows_slot,nullptr,reinterpret_cast<__half*>(s_.down_e)};
      lie_qwen_q2_panel_view view{};lie_error detail{};
      const auto status=lie_qwen_q2_panel_lookup(model_->LieQ2PanelOwner(),
          &lie_q2_panel_borrow_,static_cast<std::uint32_t>(layer-layers.begin()),
          l.ffn_down_exps.data,&request,rows,scope->ordinary_prefill,true,&view,&detail);
      if(status==LIE_OK) {
        // Accepted consumer failure is sticky; never enqueue native as retry.
        const bool ok=lie_qualify_q2_weight_panel(&request,&binding,view.mirror,
            view.plan.mirror_bytes,stream_);
        if(!ok&&error)*error="Q2 panel model consumer failed";
        return ok;
      }
      if(status!=LIE_UNSUPPORTED){if(error)*error=detail.message;return false;}
    }
  }
  return compact
      ? RoutedQ2ScaledHalfGemm(l.ffn_down_exps.data,scaled,inverse,s_.routed_tiles,
          route_.down_tiles,route_.tile_rows,s_.routed_bounds,s_.rows_slot,
          reinterpret_cast<__half*>(s_.down_e),c.hidden_size,c.expert_ff,stream_)
      : RoutedQ2ScaledGemm(l.ffn_down_exps.data,scaled,inverse,s_.routed_tiles,
          route_.down_tiles,route_.tile_rows,s_.routed_bounds,s_.rows_slot,
          s_.down_e,c.hidden_size,c.expert_ff,stream_);
}
#endif
