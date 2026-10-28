// SPDX-License-Identifier: MIT
// Enqueue only; C17 owns validation and the original model owns sticky errors.
extern "C" bool lie_hip_qwen_indexer_float_carry(
    const lie_qwen_indexer_pair_binding* binding,void* stream_handle) {
  static const bool requested=lie_kernel_variant_enabled(
      true,std::getenv("LIE_DIAG_INDEXER_QUERY_REUSE8"));
  lie_qwen_indexer_plan plan{};
  const auto variant=lie_qwen_indexer_reuse_plan_make(binding,requested,&plan);
  if(variant==LIE_QWEN_INDEXER_REUSE_REFUSED) return false;
  const auto stream=static_cast<hipStream_t>(stream_handle);
  if(variant==LIE_QWEN_INDEXER_REUSE_EIGHT) {
    hipLaunchKernelGGL(IndexerQueryFloatCarry8Score,dim3(plan.score.x,plan.score.y),dim3(256),0,stream,
        binding->query,static_cast<const __half*>(binding->keys),binding->scores,
        binding->rows,binding->position,binding->first_token,binding->ratio,
        binding->budget,binding->max_blocks);
  } else {
    hipLaunchKernelGGL(IndexerQueryFloatCarry4Score,dim3(plan.score.x,plan.score.y),dim3(256),0,stream,
        binding->query,static_cast<const __half*>(binding->keys),binding->scores,
        binding->rows,binding->position,binding->first_token,binding->ratio,
        binding->budget,binding->max_blocks);
  }
  hipLaunchKernelGGL(lie::qwen_hip::attention::SelectMarkKernel,
      dim3(plan.mark.x),dim3(256),0,stream,binding->mask,binding->scores,
      binding->position,binding->first_token,binding->ratio,binding->budget,
      binding->mask_words,binding->max_blocks);
  return true;
}
