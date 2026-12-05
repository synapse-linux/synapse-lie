// SPDX-License-Identifier: MIT
#if LIE_QWEN_HC_DOWN_TILE12_ENABLED
namespace {
bool LieOpenHcTile12Mirrors(lie_gpu_resources* resources,
    const lie_gpu_weight_mirror_source* sources, std::uint32_t count,
    std::uint64_t session_bytes, std::uint32_t sessions, std::uint64_t deferred_scratch,
    lie_gpu_weight_mirror_enqueue enqueue, lie_gpu_resources*& pending, lie_gpu_weight_mirror_owner*& owner,
    lie_gpu_weight_mirror_info* info, const char** native_reason, std::string* error) {
  const auto fail = [&](const char* reason) {
    if (error) *error = reason;
    return false;
  };
  const auto generation = sources[0].generation;
  *native_reason = nullptr;
  std::size_t free_bytes = 0, total_bytes = 0;
  if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return fail("Cannot inspect HC tile12 memory");
  std::uint64_t host_total = 0, host_available = 0;
  std::uint32_t known = 0;
  lie_error detail{};
  if (lie_memory_live_read_host(&host_total, &host_available, &known, &detail) != LIE_OK)
    return fail(detail.message);
  if (!known) { *native_reason = "host_memory_unknown"; return true; }
  const lie_gpu_weight_mirror_memory memory{free_bytes, host_total, host_available, session_bytes,
      deferred_scratch, std::uint64_t(count) * sources[0].mirror_bytes, sessions};
  lie_gpu_weight_mirror_budget budget{};
  auto status = lie_gpu_weight_mirror_budget_make(&memory, &budget, &detail);
  if (status == LIE_RESOURCE_LIMIT) { *native_reason = "memory_headroom"; return true; }
  if (status != LIE_OK) return fail(detail.message);
  if (!lie::hip_resources::Open(0, nullptr, &pending, error)) return false;

  lie_gpu_weight_mirror_options opts{};
  opts.abi_version = LIE_GPU_WEIGHT_MIRROR_OWNER_ABI;
  opts.struct_bytes = sizeof opts;
  opts.slots = count;
  opts.generation = generation;
  opts.mirror_budget = budget.mirror_bytes;
  status = lie_gpu_weight_mirror_owner_open(resources, &pending, &opts, &owner, &detail);
  if (status != LIE_OK) return fail(detail.message);
  for (std::uint32_t slot = 0; slot < count; ++slot) {
    lie_gpu_weight_mirror_view view{};
    status = lie_gpu_weight_mirror_prepare(owner, slot, &sources[slot], enqueue, nullptr, &view, &detail);
    if (status != LIE_OK) return fail(detail.message);
  }
  status = lie_gpu_weight_mirror_seal(owner, &detail);
  if (status == LIE_OK) status = lie_gpu_weight_mirror_inspect(owner, info, &detail);
  if (status != LIE_OK) return fail(detail.message);
  return true;
}
}
bool DeviceModel::LiePrepareHcDownTile12(std::uint64_t session_bytes, std::uint32_t sessions,
                                        std::uint64_t deferred_scratch, bool mtp, bool vision,
                                        std::string* error) {
  const auto fail = [&](const char* reason) {
    if (error) *error = reason;
    return false;
  };
  if (lie_hc_down_owner_ || lie_hc_down_pending_) return fail("HC-down tile12 already prepared");
  const char* setting = nullptr;
#if LIE_QWEN_HC_DOWN_TILE12_MODEL_SCREEN
  setting = std::getenv("LIE_DIAG_QWEN_HC_DOWN_TILE12");
#endif
  if (!lie_qwen_hc_down_tile12_mode_parse(setting, &lie_hc_down_mode_))
    return fail("Invalid HC-down tile12 diagnostic mode");
  const auto native = [&](const char* reason) {
    lie_hc_down_mode_ = LIE_HC_DOWN_TILE12_DISABLED;
    std::fprintf(stderr, "LIE_HC_DOWN_TILE12 {\"state\":\"native\",\"reason\":\"%s\"}\n", reason);
    return true;
  };
  if (!lie_qwen_hc_down_tile12_model_eligible(sessions, mtp, vision)) return native("request_mode");
  if (lie_hc_down_mode_ == LIE_HC_DOWN_TILE12_DISABLED) return native("diagnostic");
  if (layers_.size() != 48 || config_.hidden_size != 2560 || config_.expert_ff != 640 ||
      config_.num_experts != 512 || config_.num_experts_used != 10 ||
      config_.hc_count != 4 || config_.hc_low_rank != LIE_HC_DOWN_TILE12_ROWS)
    return native("model_scope");

  const auto routed_profile = [](const DeviceLayer& layer) {
    return lie_qwen_hc_down_tile12_routed_profile(
        static_cast<std::uint32_t>(layer.ffn_gate_exps.lie_source_type),
        static_cast<std::uint32_t>(layer.ffn_up_exps.lie_source_type),
        static_cast<std::uint32_t>(layer.ffn_down_exps.lie_source_type));
  };
  const auto profile = routed_profile(layers_.front());
  if (!profile || !std::all_of(layers_.begin(), layers_.end(),
      [&](const DeviceLayer& layer) { return routed_profile(layer) == profile; }))
    return native("routed_format");

  const auto generation = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(this));
  lie_gpu_weight_mirror_source sources[LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS]{};
  std::uint32_t count = 0;
  const auto append = [&](const DeviceTensor& w) {
    if (!lie_qwen_hc_down_tile12_source(static_cast<std::uint32_t>(w.type),
        static_cast<std::uint32_t>(w.lie_source_type), w.rows, w.cols, w.experts,
        w.data, generation, &sources[count])) return false;
    ++count;
    return true;
  };
  static_assert(LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS >= 97);
  for (const auto& layer : layers_)
    if (!append(layer.hc_attn.down) || !append(layer.hc_ffn.down)) return native("original_tensor_shape");
  if (!append(hc_head_.down)) return native("original_head_shape");

  hipDeviceProp_t properties{};
  if (hipGetDeviceProperties(&properties, 0) != hipSuccess) return fail("Cannot inspect HC-down tile12 device");
  if (std::strncmp(properties.gcnArchName, "gfx1151", 7) ||
      (properties.gcnArchName[7] && properties.gcnArchName[7] != ':') || properties.warpSize != 32)
    return native("target");
  const auto enqueue = +[](void*, const lie_gpu_weight_mirror_source* src, void* dest,
                           void* stream, lie_error* e) -> lie_status {
    if (lie_hip_qwen_hc_down_tile12_pack(src, dest, stream)) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof e->message, "HC-down tile12 packing failed");
    return LIE_BACKEND_FAILED;
  };
  lie_gpu_weight_mirror_info info{};
  const char* native_reason = nullptr;
  if (!LieOpenHcTile12Mirrors(resources_, sources, count, session_bytes, sessions, deferred_scratch,
      enqueue, lie_hc_down_pending_, lie_hc_down_owner_, &info, &native_reason, error)) return false;
  if (native_reason) return native(native_reason);
  if (info.allocated_bytes > SIZE_MAX - bytes_) return fail("HC-down tile12 resident bytes overflow");
  lie_hc_down_accounted_ = static_cast<std::size_t>(info.allocated_bytes);
  bytes_ += lie_hc_down_accounted_;
  std::fprintf(stderr, "LIE_HC_DOWN_TILE12 {\"state\":\"ready\",\"consumer\":\"%s\",\"profile\":%u,"
      "\"slots\":%u,\"pack_calls\":%llu,\"mirror_bytes\":%llu,\"preparation_ns\":%llu,"
      "\"preparation_time_valid\":%s}\n",
      lie_hc_down_mode_ == LIE_HC_DOWN_TILE12_PREPARED_PACKED ? "packed" : "native",
      profile, info.ready_slots, static_cast<unsigned long long>(info.pack_calls),
      static_cast<unsigned long long>(info.allocated_bytes), static_cast<unsigned long long>(info.preparation_ns),
      info.preparation_time_valid ? "true" : "false");
  return true;
}

bool DeviceModel::LieCloseHcDownTile12(std::string* error) {
  lie_error detail{};
  if (lie_hc_down_owner_) {
    if (lie_gpu_weight_mirror_close(&lie_hc_down_owner_, &detail) != LIE_OK) {
      if (error) *error = detail.message;
      return false;
    }
    bytes_ -= lie_hc_down_accounted_;
    lie_hc_down_accounted_ = 0;
  }
  return lie::hip_resources::Close(&lie_hc_down_pending_, error);
}
#endif

#if LIE_QWEN_HC_UP_TILE12_ENABLED
bool DeviceModel::LiePrepareHcUpTile12(std::uint64_t session_bytes, std::uint32_t sessions,
                                      std::uint64_t deferred_scratch, std::string* error) {
  const auto native = [](const char* reason) {
    std::fprintf(stderr, "LIE_HC_UP_TILE12 {\"state\":\"native\",\"reason\":\"%s\"}\n", reason);
    return true;
  };
  // The down owner has already checked the target, model and request envelope.
  if (!lie_hc_down_owner_) return native("model_scope");
  if (lie_hc_up_owner_ || lie_hc_up_pending_) {
    if (error) *error = "HC-up tile12 already prepared";
    return false;
  }
  const char* setting = nullptr;
#if LIE_QWEN_HC_UP_TILE12_MODEL_SCREEN
  setting = std::getenv("LIE_DIAG_QWEN_HC_UP_TILE12");
#endif
  lie_qwen_hc_down_tile12_mode mode;
  if (!lie_qwen_hc_down_tile12_mode_parse(setting, &mode)) {
    if (error) *error = "Invalid HC-up tile12 diagnostic mode";
    return false;
  }
  if (mode == LIE_HC_DOWN_TILE12_DISABLED) return native("diagnostic");
  const auto generation = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(this));
  lie_gpu_weight_mirror_source sources[LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS]{};
  std::uint32_t count = 0;
  const auto append = [&](const DeviceTensor& w) {
    if (!lie_qwen_hc_up_tile12_source(static_cast<std::uint32_t>(w.type),
        static_cast<std::uint32_t>(w.lie_source_type), w.rows, w.cols, w.experts,
        w.data, generation, &sources[count])) return false;
    ++count;
    return true;
  };
  for (const auto& layer : layers_)
    if (!append(layer.hc_attn.up) || !append(layer.hc_ffn.up)) return native("original_tensor_shape");
  if (!append(hc_head_.up)) return native("original_head_shape");

  const auto enqueue = +[](void*, const lie_gpu_weight_mirror_source* src, void* dest,
                           void* stream, lie_error* e) -> lie_status {
    if (lie_hip_qwen_hc_up_tile12_pack(src, dest, stream)) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof e->message, "HC-up tile12 packing failed");
    return LIE_BACKEND_FAILED;
  };
  lie_gpu_weight_mirror_info info{};
  const char* native_reason = nullptr;
  if (!LieOpenHcTile12Mirrors(resources_, sources, count, session_bytes, sessions, deferred_scratch,
      enqueue, lie_hc_up_pending_, lie_hc_up_owner_, &info, &native_reason, error)) return false;
  if (native_reason) return native(native_reason);
  if (info.allocated_bytes > SIZE_MAX - bytes_) {
    if (error) *error = "HC-up tile12 resident bytes overflow";
    return false;
  }
  lie_hc_up_accounted_ = static_cast<std::size_t>(info.allocated_bytes);
  bytes_ += lie_hc_up_accounted_;
  lie_hc_up_consume_ = mode == LIE_HC_DOWN_TILE12_PREPARED_PACKED;
  std::fprintf(stderr, "LIE_HC_UP_TILE12 {\"state\":\"ready\",\"consumer\":\"%s\","
      "\"slots\":%u,\"pack_calls\":%llu,\"mirror_bytes\":%llu,\"preparation_ns\":%llu,"
      "\"preparation_time_valid\":%s}\n",
      lie_hc_up_consume_ ? "packed" : "native", info.ready_slots,
      static_cast<unsigned long long>(info.pack_calls),
      static_cast<unsigned long long>(info.allocated_bytes), static_cast<unsigned long long>(info.preparation_ns),
      info.preparation_time_valid ? "true" : "false");
  return true;
}

bool DeviceModel::LieCloseHcUpTile12(std::string* error) {
  lie_error detail{};
  if (lie_hc_up_owner_) {
    if (lie_gpu_weight_mirror_close(&lie_hc_up_owner_, &detail) != LIE_OK) {
      if (error) *error = detail.message;
      return false;
    }
    bytes_ -= lie_hc_up_accounted_;
    lie_hc_up_accounted_ = 0;
  }
  return lie::hip_resources::Close(&lie_hc_up_pending_, error);
}
#endif
