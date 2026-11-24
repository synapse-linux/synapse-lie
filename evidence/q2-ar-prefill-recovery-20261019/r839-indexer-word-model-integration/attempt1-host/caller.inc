// SPDX-License-Identifier: MIT
#if defined(LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC) && LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC
bool IndexerWordMarkEnabled() {
  static const bool enabled=[] {
    const char* value=std::getenv("LIE_DIAG_INDEXER_WORD_MARK");
    return value && std::strcmp(value,"1")==0;
  }();
  return enabled;
}
#endif
bool IndexerFloatCarryEnabled() {
#if defined(LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC) && LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC
  static const bool enabled=[] {
    const char* value=std::getenv("LIE_DIAG_INDEXER_FLOAT_CARRY");
    return value && std::strcmp(value,"1")==0;
  }();
  return enabled;
#elif defined(LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED) && LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED
  return true;
#else
  return false;
#endif
}

bool Probe::run([[maybe_unused]] std::uint32_t n_tokens,[[maybe_unused]] std::uint32_t start_pos,
    std::uint32_t n,std::uint32_t t0,const std::uint32_t* pos,
    [[maybe_unused]] bool ordinary_indexer_prefill,[[maybe_unused]] bool prefill_phase,
    [[maybe_unused]] std::string* error_msg) {
#if (defined(LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED) && LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED) || (defined(LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC) && LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC)
      const lie_qwen_indexer_pair_request pair_request{
          n_tokens,start_pos,n,t0,c.indexer_heads,c.indexer_head_dim,
          c.compress_ratio,c.indexer_top_k/c.compress_ratio,
          mask_words_,attention_route.max_blocks,
          IndexerFloatCarryEnabled(),true,ordinary_indexer_prefill,!prefill_phase};
      if (lie_qwen_indexer_float_carry_select(&pair_request)) {
        const lie_qwen_indexer_pair_binding binding{
            s_.iq+static_cast<std::size_t>(t0)*c.indexer_heads*c.indexer_head_dim,
            s.block_k,s_.mask+static_cast<std::size_t>(t0)*mask_words_,s_.scores,pos,
            static_cast<std::size_t>(n)*c.indexer_heads*c.indexer_head_dim*4,
            static_cast<std::size_t>(attention_route.max_blocks)*c.indexer_head_dim*2,
            static_cast<std::size_t>(n)*mask_words_*4,
            static_cast<std::size_t>(n)*attention_route.max_blocks*4,
            n,t0,c.compress_ratio,c.indexer_top_k/c.compress_ratio,
            mask_words_,attention_route.max_blocks};
        const bool indexer_submitted =
#if defined(LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC) && LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC
            lie_qwen_indexer_mark_word_select(&pair_request,IndexerWordMarkEnabled()) ?
                lie_hip_qwen_indexer_float_carry_word(&binding,stream_) :
#endif
                lie_hip_qwen_indexer_float_carry(&binding,stream_);
        if (!indexer_submitted) {
          AssignError(error_msg,"indexer float-carry binding refused");
          return false; // Accepted work must never retry another producer.
        }
      } else
#endif
      {
      SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                               c.indexer_head_dim,
                   s.block_k,
                   s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                   s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                   c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                   mask_words_, attention_route.max_blocks, stream_);
      }
  return true;
}
