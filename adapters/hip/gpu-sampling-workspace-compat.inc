// SPDX-License-Identifier: MIT
// Retained MIT Gufo a38917ab legacy workspace SDK allocation/retirement.
// This is transitional adapter ownership, not an owned C17 allocator claim.
std::size_t EstimateGpuSamplingWorkspaceBytes(std::size_t vocab_size,
                                              std::size_t penalty_capacity) {
  GpuSamplingWorkspace workspace;
  workspace.vocab_size = vocab_size;
  workspace.penalty_capacity = penalty_capacity;
  HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(
      nullptr, workspace.sort_temp_storage_bytes,
      workspace.adjusted_logits, workspace.sorted_logits,
      workspace.token_ids, workspace.sorted_token_ids, vocab_size));
  return workspace.SizeBytes();
}

void AllocateGpuSamplingWorkspace(GpuSamplingWorkspace* workspace,
                                  std::size_t vocab_size,
                                  std::size_t penalty_capacity) {
  std::size_t checked_bytes=0;
  if (workspace == nullptr || vocab_size == 0 ||
      !lie_gpu_sampling_workspace_bytes(vocab_size,penalty_capacity,0,&checked_bytes)) {
    throw std::invalid_argument("invalid GPU sampling workspace request");
  }
  FreeGpuSamplingWorkspace(workspace);
  workspace->vocab_size = vocab_size;
  workspace->penalty_capacity = penalty_capacity;
  try {
    HIP_CHECK(
        hipMalloc(&workspace->adjusted_logits, vocab_size * sizeof(float)));
    HIP_CHECK(
        hipMalloc(&workspace->sorted_logits, vocab_size * sizeof(float)));
    HIP_CHECK(
        hipMalloc(&workspace->token_ids, vocab_size * sizeof(std::uint32_t)));
    HIP_CHECK(hipMalloc(&workspace->sorted_token_ids,
                        vocab_size * sizeof(std::uint32_t)));
    if (penalty_capacity > 0) {
      HIP_CHECK(hipMalloc(&workspace->penalties,
                          penalty_capacity * sizeof(sampling::TokenPenalty)));
      HIP_CHECK(hipMalloc(&workspace->draft_candidate_ids,
                          penalty_capacity * sizeof(std::uint32_t)));
      HIP_CHECK(hipMalloc(&workspace->draft_candidate_probabilities,
                          penalty_capacity * sizeof(float)));
    }
    HIP_CHECK(
        hipMalloc(&workspace->speculative_accepted, sizeof(std::uint32_t)));
    HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(
        nullptr, workspace->sort_temp_storage_bytes,
        workspace->adjusted_logits, workspace->sorted_logits,
        workspace->token_ids, workspace->sorted_token_ids, vocab_size));
    HIP_CHECK(hipMalloc(&workspace->sort_temp_storage,
                        workspace->sort_temp_storage_bytes));
  } catch (...) {
    FreeGpuSamplingWorkspace(workspace);
    throw;
  }
}

void FreeGpuSamplingWorkspace(GpuSamplingWorkspace* workspace) noexcept {
  if (workspace == nullptr) {
    return;
  }
  const auto free_buffer = [](auto*& pointer) {
    if (pointer != nullptr) {
      (void)hipFree(pointer);
      pointer = nullptr;
    }
  };
  free_buffer(workspace->adjusted_logits);
  free_buffer(workspace->sorted_logits);
  free_buffer(workspace->token_ids);
  free_buffer(workspace->sorted_token_ids);
  free_buffer(workspace->penalties);
  free_buffer(workspace->draft_candidate_ids);
  free_buffer(workspace->draft_candidate_probabilities);
  free_buffer(workspace->speculative_accepted);
  free_buffer(workspace->sort_temp_storage);
  workspace->sort_temp_storage_bytes = 0;
  workspace->vocab_size = 0;
  workspace->penalty_capacity = 0;
}

