// SPDX-License-Identifier: MIT
#if LIE_QWEN_HC_DOWN_TILE12_ENABLED
bool Executor::LieBindHcDownTile12(std::string* error) {
#if LIE_QWEN_HC_UP_TILE12_ENABLED
  if (model_->LieHcUpTile12Consume()) {
    lie_error detail{};
    if (lie_gpu_weight_mirror_acquire(model_->LieHcUpTile12Owner(), &lie_hc_up_borrow_, &detail) != LIE_OK) {
      AssignError(error, detail.message);
      return false;
    }
  }
#endif
  auto* owner = model_->LieHcDownTile12Owner();
  if (!owner || model_->LieHcDownTile12Mode() != LIE_HC_DOWN_TILE12_PREPARED_PACKED) return true;
  lie_error detail{};
  if (lie_gpu_weight_mirror_acquire(owner, &lie_hc_down_borrow_, &detail) != LIE_OK) {
    AssignError(error, detail.message);
    return false;
  }
  return true;
}

bool Executor::LieDropHcDownTile12(std::string* error) {
#if LIE_QWEN_HC_UP_TILE12_ENABLED
  if (lie_hc_up_borrow_.owner) {
    lie_error detail{};
    if (lie_gpu_weight_mirror_drop(model_->LieHcUpTile12Owner(), &lie_hc_up_borrow_, &detail) != LIE_OK) {
      AssignError(error, detail.message);
      return false;
    }
  }
#endif
  if (!lie_hc_down_borrow_.owner) return true;
  lie_error detail{};
  if (lie_gpu_weight_mirror_drop(model_->LieHcDownTile12Owner(), &lie_hc_down_borrow_, &detail) != LIE_OK) {
    AssignError(error, detail.message);
    return false;
  }
  return true;
}

bool Executor::LieHcDownTile12(const void* source, const float* input, float* output,
                              bool* handled, std::string* error, bool activate) const {
  *handled = false;
  if (!lie_hc_down_borrow_.owner) return true;
  lie_gpu_weight_mirror_view view{};
  lie_error detail{};
  const auto status = lie_gpu_weight_mirror_find(model_->LieHcDownTile12Owner(), &lie_hc_down_borrow_,
                                               source, &view, &detail);
  if (status == LIE_UNSUPPORTED) return true;
  if (status != LIE_OK) {
    AssignError(error, detail.message);
    return false;
  }
  const bool enqueued = activate
      ? lie_hip_qwen_hc_down_tile12_silu(&view, input, output, stream_)
      : lie_hip_qwen_hc_down_tile12(&view, input, output, stream_);
  if (!enqueued) {
    AssignError(error, "HC-down tile12 projection failed");
    return false;
  }
  *handled = true;
  return true;
}
#endif

#if LIE_QWEN_HC_UP_TILE12_ENABLED
bool Executor::LieHcUpTile12(const void* source, const float* low, const float* normalized,
    const float* inject_weights, float* mixed, float* inject, bool* handled, std::string* error,
    void** packed_q8) const {
  *handled = false;
  if (!lie_hc_up_borrow_.owner) return true;
  lie_gpu_weight_mirror_view view{};
  lie_error detail{};
  const auto status = lie_gpu_weight_mirror_find(model_->LieHcUpTile12Owner(), &lie_hc_up_borrow_,
      source, &view, &detail);
  if (status == LIE_UNSUPPORTED) return true;
  if (status != LIE_OK) {
    AssignError(error, detail.message);
    return false;
  }
  void* slot = packed_q8 ? s_.x_q8[lie_qwen_stage_next_q8_slot(&stage_cache_)] : nullptr;
  const bool enqueued = packed_q8
      ? lie_hip_qwen_hc_up_tile12_publish_q8(&view, low, normalized, inject_weights,
            mixed, inject, slot, stream_)
      : lie_hip_qwen_hc_up_tile12(&view, low, normalized, inject_weights, mixed, inject, stream_);
  if (!enqueued) {
    AssignError(error, "HC-up tile12 mixer failed");
    return false;
  }
  if (packed_q8) *packed_q8 = slot;
  *handled = true;
  return true;
}
#endif
