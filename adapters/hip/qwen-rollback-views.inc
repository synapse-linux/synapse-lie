// SPDX-License-Identifier: MIT
// Included inside the guarded ROCm executor namespace.
static bool LieBatchFirstView() {
  const char* value = std::getenv("LIE_DIAG_QWEN_BATCH_FIRST_VIEW");
  return value && std::strcmp(value, "1") == 0;
}

bool Session::LieRestoreViews(std::string* error) {
  const auto& c = owner_->config();
  const auto state_bytes = std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim *
                           c.ssm_head_dim * sizeof(float);
  const auto conv_bytes = std::size_t{c.ssm_conv_kernel - 1} *
                          c.SsmConvChannels() * sizeof(float);
  struct Transfer {
    hipStream_t stream;
    std::string* error;
  } transfer{owner_->stream(), error};
  return lie_qwen_gdn_restore_views(linear_.data(), linear_.size(), &lie_gdn_rotated_,
      state_bytes, conv_bytes, &transfer,
      [](void* ctx, float* to, const float* from, std::size_t bytes) {
        auto& t = *static_cast<Transfer*>(ctx);
        return Check(hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToDevice, t.stream),
                     "recurrent view restore", t.error);
      },
      [](void* ctx) {
        auto& t = *static_cast<Transfer*>(ctx);
        return Check(hipStreamSynchronize(t.stream), "recurrent view drain", t.error);
      });
}
