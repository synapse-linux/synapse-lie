#define LIE_INDEXER_PLAN_MAKE lie_qwen_indexer_float_carry_plan_make
#define lie_hip_qwen_indexer_pair lie_hip_qwen_indexer_float_carry
#define IndexerQueryPairScore IndexerQueryFloatCarry4Score
extern "C" bool lie_hip_qwen_indexer_pair(const lie_qwen_indexer_pair_binding* b,
                                              void* stream_handle) {
  lie_qwen_indexer_plan p{};
  if(!LIE_INDEXER_PLAN_MAKE(b,&p)) return false;
  const auto stream=static_cast<hipStream_t>(stream_handle);
  hipLaunchKernelGGL(IndexerQueryPairScore,dim3(p.score.x,p.score.y),dim3(256),0,stream,
      b->query,static_cast<const __half*>(b->keys),b->scores,b->rows,b->position,
      b->first_token,b->ratio,b->budget,b->max_blocks);
  hipLaunchKernelGGL(lie::qwen_hip::attention::SelectMarkKernel,
      dim3(p.mark.x),dim3(256),0,stream,b->mask,b->scores,b->position,b->first_token,
      b->ratio,b->budget,b->mask_words,b->max_blocks);
  return true;
}
#undef IndexerQueryPairScore
#undef lie_hip_qwen_indexer_pair
#undef LIE_INDEXER_PLAN_MAKE
extern "C" bool lie_hip_qwen_indexer_word_mark(
    const lie_qwen_indexer_pair_binding* binding, void* stream_handle) {
  lie_qwen_indexer_plan plan{};
  if (!lie_qwen_indexer_float_carry_plan_make(binding, &plan)) return false;
  hipLaunchKernelGGL(lie::qwen_hip::indexer_word::IndexerWordMarkKernel,
      dim3(plan.mark.x), dim3(256), 0, static_cast<hipStream_t>(stream_handle),
      binding->mask, binding->scores, binding->position, binding->first_token,
      binding->ratio, binding->budget, binding->mask_words, binding->max_blocks);
  return true;
}
