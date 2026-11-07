// SPDX-License-Identifier: MIT
// Enqueue only. C17 owns span validation; the model owns stream errors and
// borrowed lifetimes. Both entries use exactly one shared four-query scorer.
namespace {
template<bool Word>
bool IndexerFloatCarrySubmit(const lie_qwen_indexer_pair_binding* b,
                            void* stream_handle) {
  lie_qwen_indexer_plan p{};
  if(!lie_qwen_indexer_float_carry_plan_make(b,&p)) return false;
  const auto stream=static_cast<hipStream_t>(stream_handle);
  hipLaunchKernelGGL(IndexerQueryFloatCarry4Score,
      dim3(p.score.x,p.score.y),dim3(256),0,stream,
      b->query,static_cast<const __half*>(b->keys),b->scores,b->rows,b->position,
      b->first_token,b->ratio,b->budget,b->max_blocks);
  if constexpr(Word) {
    hipLaunchKernelGGL(lie::qwen_hip::indexer_word::IndexerWordMarkKernel,
        dim3(p.mark.x),dim3(256),0,stream,b->mask,b->scores,b->position,
        b->first_token,b->ratio,b->budget,b->mask_words,b->max_blocks);
  } else {
    hipLaunchKernelGGL(lie::qwen_hip::attention::SelectMarkKernel,
        dim3(p.mark.x),dim3(256),0,stream,b->mask,b->scores,b->position,
        b->first_token,b->ratio,b->budget,b->mask_words,b->max_blocks);
  }
  return true;
}
}
extern "C" bool lie_hip_qwen_indexer_float_carry(
    const lie_qwen_indexer_pair_binding* b,void* stream) {
  return IndexerFloatCarrySubmit<false>(b,stream);
}
extern "C" bool lie_hip_qwen_indexer_float_carry_word(
    const lie_qwen_indexer_pair_binding* b,void* stream) {
  return IndexerFloatCarrySubmit<true>(b,stream);
}
