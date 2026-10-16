// SPDX-License-Identifier: MIT
// Exact selected MIT Gufo f783fedb/r39 heuristic. CPU fake SDK only.
constexpr std::size_t kHipblasLtMaxAlgorithms = 16;
constexpr std::size_t kHipblasLtWideFfnThreshold = 3;
constexpr std::size_t kHipblasLtLargeBatch = 256;
constexpr std::size_t kHipblasLtLargeWideRank = 4;
constexpr std::size_t kHipblasLtTallRank = 5;

[[nodiscard]] std::size_t SelectHipblasLtHeuristicRank(
    std::size_t batch_size, std::size_t m, std::size_t k,
    std::size_t result_count) noexcept {
  if (batch_size >= kHipblasLtLargeBatch) {
    if (m <= 1024) {
      return kHipblasLtLargeWideRank;
    }
    return k >= kHipblasLtWideFfnThreshold * m ? kHipblasLtTallRank
                                               : kHipblasLtLargeWideRank;
  }
  const std::size_t tall_m_threshold = batch_size >= 128 ? k : 2 * k;
  if (m > tall_m_threshold || k >= kHipblasLtWideFfnThreshold * m) {
    return kHipblasLtTallRank;
  }
  return result_count - 1;
}

[[nodiscard]] bool IsUsable(const hipblasLtMatmulHeuristicResult_t& result,
                            std::size_t workspace_capacity) noexcept {
  return result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= workspace_capacity;
}

[[nodiscard]] bool SelectHeuristicAlgorithm(hipblasLtHandle_t handle,
                                            HipblasLtPlan& plan,
                                            std::size_t workspace_capacity) {
  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
    return false;
  }
  const auto preference_status = hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &workspace_capacity, sizeof(workspace_capacity));

  std::vector<hipblasLtMatmulHeuristicResult_t> results(
      kHipblasLtMaxAlgorithms);
  int result_count = 0;
  const auto heuristic_status =
      preference_status == HIPBLAS_STATUS_SUCCESS
          ? hipblasLtMatmulAlgoGetHeuristic(
                handle, plan.operation, plan.a_layout, plan.x_layout,
                plan.y_layout, plan.y_layout, preference,
                static_cast<int>(results.size()), results.data(), &result_count)
          : preference_status;
  (void)hipblasLtMatmulPreferenceDestroy(preference);

  if (heuristic_status != HIPBLAS_STATUS_SUCCESS || result_count <= 0) {
    return false;
  }

  const auto result_span =
      std::span(results.data(), static_cast<std::size_t>(result_count));
  const auto preferred_rank = SelectHipblasLtHeuristicRank(
      plan.batch_size, plan.m, plan.k, result_span.size());
  if (preferred_rank < result_span.size() &&
      IsUsable(result_span[preferred_rank], workspace_capacity)) {
    plan.algorithm = result_span[preferred_rank].algo;
    plan.workspace_bytes = result_span[preferred_rank].workspaceSize;
    return true;
  }

  const auto fallback = std::ranges::find_if(
      result_span,
      [&](const auto& result) { return IsUsable(result, workspace_capacity); });
  if (fallback == result_span.end()) {
    return false;
  }
  plan.algorithm = fallback->algo;
  plan.workspace_bytes = fallback->workspaceSize;
  return true;
}
