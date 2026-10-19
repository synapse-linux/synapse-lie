// SPDX-License-Identifier: MIT
// Exact selected rollback resource retirement; fake HIP release only.
bool Session::TrimRollback(std::uint32_t depth,std::string *error) {
  if (depth >= rollback_depth_)
    return true;
  // Retire only verifier graphs borrowing rows that will be released. The
  // original warm shape set remains; a later grow captures the new addresses.
  const auto discard=[](void *context,std::uint64_t key) {
    const auto depth=*static_cast<const std::uint32_t*>(context);
    return (key & (std::uint64_t{1} << 32)) != 0 &&
           (key & (std::uint64_t{1} << 40)) == 0 &&
           (key & 0xFFFFU) > depth + 1;
  };
  if(!InvalidateGraphs(graphs_,discard,&depth,false,true,error))return false;
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ =
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_,
                           depth) -
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_, 0);
  ngram_snapshots_.resize(depth);
  return true;
}
