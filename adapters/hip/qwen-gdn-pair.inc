// SPDX-License-Identifier: MIT
// The public session is logically const during export. Only the internal
// representation of the accepted recurrent frontier may change.
bool Session::LieFlushPair(std::string* error) const {
  if (!lie_gdn_pair_.pending && !lie_gdn_pair_.issued) return true;
  struct Transfer {
    hipStream_t stream;
    std::string* error;
  } transfer{owner_->stream(), error};
  if (lie_qwen_gdn_pair_flush(&lie_gdn_pair_, linear_.data(), linear_.size(), &transfer,
      [](void* ctx, float* state, RollbackRows rows) {
        auto& t = *static_cast<Transfer*>(ctx);
        return lie_hip_qwen_gdn_restore(state, rows, 2, 16, 48, t.stream) &&
            Check(hipGetLastError(), "recurrent update", t.error);
      },
      [](void* ctx) {
        auto& t = *static_cast<Transfer*>(ctx);
        return Check(hipStreamSynchronize(t.stream), "recurrent update drain", t.error);
      })) return true;
  if (error && error->empty()) *error = "unresolved recurrent pair";
  return false;
}
