# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Source/SSD identity checks only. No HIP discovery, model, network or GPU.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
unset(LIE_QWEN_F32_PREFILL_ATTENTION)
lie_qwen_f32_prefill_selection(ON selected)
if(NOT selected)
  message(FATAL_ERROR "F32 prefill must be the owned provider default")
endif()
lie_qwen_f32_prefill_selection(OFF selected)
if(selected)
  message(FATAL_ERROR "Independent upstream control selected owned numerics")
endif()
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
lie_variant_files(ON ON before before_changed)
lie_qwen_numerical_identity(ON old_identity)
file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-q2-optimized-edits.json" hash)
file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-mtp-compact-inject-edits.json" inject_hash)
if(NOT old_identity STREQUAL "q2-optimized-${hash}/mtp-compact-inject-${inject_hash}")
  message(FATAL_ERROR "MTP compact-tail repair must invalidate earlier SSD state")
endif()
set(LIE_HIP_ARCHITECTURE gfx1151)
lie_qwen_numerical_identity(ON guarded_identity)
file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-mtp-guarded-batch-target-edits.json" guarded_hash)
file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-mtp-c1-q4-routed-edits.json" q4_verify_hash)
file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-mtp-c1-q2-gate-edits.json" q2_gate_hash)
file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-c1-ssm-project-conv-edits.json" ssm_hash)
set(prompt_inputs "")
foreach(recipe halo-prompt target-prompt-bindings q2-gdn-panel16 q2-mtp-prefill-hc
               q4-mtp-late-prefill q2-prefill-deferred-residual)
  file(SHA256 "${REPOSITORY}/adapters/gufo-state/qwen-${recipe}-edits.json" input)
  string(APPEND prompt_inputs "${input}")
endforeach()
string(SHA256 prompt_hash "${prompt_inputs}")
if(NOT guarded_identity STREQUAL "${old_identity}/guarded-batch-${guarded_hash}/halo-prompt-${prompt_hash}/mtp-c1-q4-routed-${q4_verify_hash}/mtp-c1-q2-gate-${q2_gate_hash}/ssm-project-conv-c1-${ssm_hash}")
  message(FATAL_ERROR "Guarded decode and its selected SSM epilogue need distinct SSD identity")
endif()
set(engine src/models/qwen38_flash_next/engine.cpp)
lie_variant_files(ON ON guarded guarded_changed)
string(JSON guarded_executor GET "${guarded_changed}" src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
string(JSON guarded_batch_tail GET "${guarded_changed}" src/models/qwen38_flash_next/kernels/rocm/batch.cpp)
# The target publishes only the decode frontier. No runtime flag or dead
# branch can re-enable a predictor pass over prompt tokens.
function(assert_decode_seeded code_variable)
  string(FIND "${${code_variable}}" "bool Executor::Forward(Session&" start)
  string(FIND "${${code_variable}}" "bool Executor::MtpForward(Session&" predictor)
  if(start LESS 0 OR predictor LESS_EQUAL start)
    message(FATAL_ERROR "${code_variable} cannot delimit target and predictor")
  endif()
  math(EXPR length "${predictor} - ${start}")
  string(SUBSTRING "${${code_variable}}" ${start} ${length} target_body)
  if(target_body MATCHES "Mtp(Forward|Body|Hidden)[ \t\r\n]*[(]" OR
     ${code_variable} MATCHES "LazyMtpPrefill|LIE_QWEN_MTP_LAZY_PREFILL")
    message(FATAL_ERROR "${code_variable} still contains a prompt predictor path")
  endif()
  string(FIND "${target_body}" "session.mtp_.position = session.position_ - 1;" cursor)
  string(FIND "${target_body}" "session.mtp_.blocks = session.mtp_.position / c.compress_ratio;" blocks)
  if(cursor LESS 0 OR blocks LESS cursor)
    message(FATAL_ERROR "${code_variable} lost the first draft frontier")
  endif()
endfunction()
assert_decode_seeded(guarded_executor)
# DS4 snapshots retain the unrounded context. The kernel address mask
# still needs bit_ceil, while both allocations and admission must agree.
set(LIE_QWEN_KVC_COMPACT_INDEX ON)
lie_variant_files(ON ON compact compact_changed)
unset(LIE_QWEN_KVC_COMPACT_INDEX)
string(JSON compact_executor GET "${compact_changed}" src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
foreach(fragment IN ITEMS
    "return static_cast<std::uint32_t>(std::bit_ceil(context))"
    "s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context)"
    "static_cast<std::size_t>(max_context) * c.indexer_head_dim"
    "std::size_t{max_context} * c.indexer_head_dim,"
    "std::size_t{max_context} * c.indexer_head_dim * sizeof(float)")
  string(FIND "${compact_executor}" "${fragment}" present)
  if(present LESS 0)
    message(FATAL_ERROR "KVC index storage or mask changed: ${fragment}")
  endif()
endforeach()
foreach(fragment IN ITEMS "static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim"
    "std::size_t{s->index_capacity_} * c.indexer_head_dim"
    "std::size_t{IndexerCapacity(c, options_.max_batch, max_context)}")
  string(FIND "${guarded_executor}" "${fragment}" before_at)
  string(FIND "${compact_executor}" "${fragment}" after_at)
  if(before_at LESS 0 OR NOT after_at LESS 0)
    message(FATAL_ERROR "KVC index storage escaped the optimized Halo path: ${fragment}")
  endif()
endforeach()
# An uneven AR cohort can retire down to one row. The last output must
# carry the same decode flag as direct C1, without widening verification.
foreach(fragment IN ITEMS
    "if (rows == 1 && !items.front().speculative && !items.front().session->mtp_enabled_)"
    "return Dense(model_->output(), base.mixed, batch_logits_, rows, error, true);"
    "return DenseBatch(model_->output(), base.mixed, batch_logits_, rows, error);")
  string(FIND "${guarded_batch_tail}" "${fragment}" present)
  if(present LESS 0)
    message(FATAL_ERROR "Singleton AR vocabulary contract missing from ForwardBatch: ${fragment}")
  endif()
endforeach()
# Only the wide verifier in the guarded recipe may request packed HC rows.
string(JSON earlier_batch GET "${before_changed}" src/models/qwen38_flash_next/kernels/rocm/batch.cpp)
foreach(fragment IN ITEMS "false, std::getenv(\"LIE_DIAG_QWEN_Q4_GATE_ONE\")"
    "gate_one && route == MtpBatchTarget::kQ4"
    "allow_iq2_cohort && rows == 16 && l.ffn_down_exps.type == core::GgmlType::kMXFP4"
    "target_gate ? lie_qwen_mmq_moe_q4_gate_target" ": lie_qwen_mmq_moe_gated_vec")
  string(FIND "${guarded_batch_tail}" "${fragment}" present)
  if(present LESS 0 OR earlier_batch MATCHES "LIE_DIAG_QWEN_Q4_GATE_ONE")
    message(FATAL_ERROR "Single-pass Q4 verification escaped its guard or lost fallback: ${fragment}")
  endif()
endforeach()
string(JSON gate_mmq GET "${guarded_changed}" src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.hip.cpp)
foreach(fragment IN ITEMS "bool q4_gate_target = false" "if (q4_gate_target)"
    "lie_hip_qwen_moe_q4_gate_target(&shape, n_experts" "true, 0, 0, false, true)")
  string(FIND "${gate_mmq}" "${fragment}" present)
  if(present LESS 0)
    message(FATAL_ERROR "Missing guarded Q4 verification dispatch: ${fragment}")
  endif()
endforeach()
# Each HC block can publish its normalization before a peer has read inject.
# Keep the real composed binding disjoint in both provider recipes.
foreach(variant IN ITEMS earlier_batch guarded_batch_tail)
  foreach(fragment IN ITEMS "tail.inject = base.inject" "if (dst == src && i == r)"
          "const auto r = final_rows[i]" "copy(tail.inject, base.inject,")
    string(FIND "${${variant}}" "${fragment}" found)
    if(found LESS 0 OR "${${variant}}" MATCHES "tail[.]inject = base[.]mtp_h")
      message(FATAL_ERROR "MTP compact-tail storage regression in ${variant}: ${fragment}")
    endif()
  endforeach()
endforeach()
foreach(fragment IN ITEMS "wide_q2 = target_forward && route == MtpBatchTarget::kQ2"
    "rows > kDecodeRows && rows <= 2 * kDecodeRows" "wide_q2 && options_.lie_q2_verify_hc_up"
    "lie_hip_qwen_small_gemm_rows_hc_packed("
    "else if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))")
  string(FIND "${guarded_batch_tail}" "${fragment}" present)
  if(present LESS 0 OR earlier_batch MATCHES "lie_q2_verify_hc_up")
    message(FATAL_ERROR "Packed HC up lost its guarded target or fallback: ${fragment}")
  endif()
endforeach()
# The wide Q8 switch is scoped to the target output at the layer boundary.
foreach(fragment IN ITEMS "const char* target_q8 = rows > kDecodeRows && rows <= 16 &&"
    "(q8_target == MtpBatchTarget::kQ2 || q8_target == MtpBatchTarget::kQ4)"
    "target_q8 && std::strcmp(target_q8, \"gufo\") == 0"
    "q8_target == MtpBatchTarget::kQ2 && std::strcmp(target_q8, \"1\") == 0"
    "? lie_hip_qwen_q8_target_output_biased(projection.data, base.x_q8t"
    "LIE_DIAG_QWEN_BATCH_Q8_OUTPUT" "projection = l.linear ? l.ssm_out : l.attn_out"
    "grouped_output && lie_qwen_vector_target_output_plan_make("
    "lie_hip_qwen_q8_target_output(projection.data, base.x_q8t"
    "else if (!DenseBatch(projection, values, base.block_out, rows, error))")
  string(FIND "${guarded_batch_tail}" "${fragment}" present)
  if(present LESS 0 OR earlier_batch MATCHES "LIE_DIAG_QWEN_BATCH_Q8_OUTPUT")
    message(FATAL_ERROR "Grouped Q8 target output lost its guard or fallback: ${fragment}")
  endif()
endforeach()
# Paired rejection can borrow row zero only inside a grouped Q2 target.
# Both graph capture/replay and slot retirement require canonical addresses.
string(JSON earlier_executor GET "${before_changed}" src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
foreach(fragment IN ITEMS "options_.lie_q2_verify_gdn_pair && batch_gdn"
    "options_.lie_q2_verify_gdn_narrow ? lie_qwen_gdn_pair_group_shape : lie_qwen_gdn_pair_shape"
    "pair_shape(items.size(), rows" "item.speculative && item.tokens.size() == 2"
    "!item.session->lie_gdn_rotated_" "item.session->VisionLayout().PrefixLength() == 0"
    "lie_qwen_gdn_pair_begin(" "lie_qwen_gdn_pair_bind(" "else if (!s.LieFlushPair(error))"
    "lie_hip_qwen_gdn_pair_batch(" "lie_hip_qwen_gdn_batch(")
  string(FIND "${guarded_batch_tail}" "${fragment}" selected)
  if(selected LESS 0 OR earlier_batch MATCHES "lie_qwen_gdn_pair_begin")
    message(FATAL_ERROR "Deferred GDN pair escaped its guarded batch contract or lacks ${fragment}")
  endif()
endforeach()
foreach(fragment IN ITEMS "if (!depth && !LieFlushPair(error))"
    "if (!session.LieFlushPair(error_msg)) return false;\n  // Single-session graphs"
    "if (!session.LieFlushPair(error_msg)) return false;\n  SnapshotHeader h"
    "session.lie_gdn_pair_ = {}" "pair reset drain" "lie_qwen_gdn_pair_finish("
    "else if (!deferred) {\n        RestoreGdnState(" "return commit_pair()")
  string(FIND "${guarded_executor}" "${fragment}" selected)
  if(selected LESS 0 OR earlier_executor MATCHES "LieFlushPair")
    message(FATAL_ERROR "Missing guarded pair transition or incompatible executor: ${fragment}")
  endif()
endforeach()
string(FIND "${guarded_batch_tail}" "batch_gdn && session.spec_tokens_ == 2 &&" paired_view)
string(FIND "${guarded_batch_tail}" "MtpBatchTargetScope::Current() == MtpBatchTarget::kQ2" guarded_view)
string(FIND "${guarded_executor}" "keep == 1 && n == 2 && LieBatchFirstView()" rejected_view)
string(FIND "${guarded_executor}" "if (!depth && lie_gdn_rotated_ && !LieRestoreViews(error))" before_retire)
string(FIND "${guarded_executor}" "session.lie_gdn_rotated_ && !session.LieRestoreViews(error_msg)" before_graph)
string(FIND "${guarded_executor}" "lie_qwen_gdn_take_first(session.linear_.data()" publish)
if(paired_view LESS 0 OR guarded_view LESS 0 OR rejected_view LESS 0 OR
   before_retire LESS 0 OR before_graph LESS 0 OR publish LESS 0 OR
   earlier_executor MATCHES "LieRestoreViews")
  message(FATAL_ERROR "Grouped Q2 recurrent views lost the target or lifetime guard")
endif()
string(FIND "${guarded_executor}" "if (expert_stop != RoutedExpertStop::kGateReady && !GatedExperts" cohort_resume)
string(FIND "${guarded_batch_tail}" "RoutedExpertStop::kGateReady);" cohort_call)
if(cohort_resume LESS 0 OR cohort_call LESS 0 OR guarded_executor MATCHES "ExpertInputLoan")
  message(FATAL_ERROR "Guarded IQ2 resume must compose without the F32 expert-input handoff")
endif()
string(JSON guarded_engine GET "${guarded_changed}" "${engine}")
string(JSON unguarded_engine GET "${before_changed}" "${engine}")
foreach(fragment IN ITEMS "const bool plain_vector = price_vector && *batch_drafts == 0"
    "plain_vector && rocm::Executor::LieVectorKvEnabled()"
    "false, std::getenv(\"LIE_DIAG_QWEN_BATCH_Q4_PLAIN\")"
    "plain_q4_enabled && plain_vector &&"
    "target == rocm::MtpBatchTarget::kQ4 && items.size() == requests.size()"
    "total_rows == items.size() && std::ranges::all_of(items"
    "!item.speculative && item.tokens.size() == 1"
    "plain_q4 ? &plain_layers : nullptr")
  string(FIND "${guarded_engine}" "${fragment}" present)
  if(present LESS 0 OR unguarded_engine MATCHES "LIE_DIAG_QWEN_BATCH_Q4_PLAIN")
    message(FATAL_ERROR "Guarded Q4 anchor-only selection mismatch: ${fragment}")
  endif()
endforeach()
foreach(fragment IN ITEMS "ordinary_ar || plain_q4_layers != nullptr, true, plain_q4_layers"
    "if (plain_q4_layers) ++*plain_q4_layers" "items[i].session->mtp_enabled_")
  string(FIND "${guarded_batch_tail}" "${fragment}" present)
  if(present LESS 0 OR earlier_batch MATCHES "plain_q4_layers")
    message(FATAL_ERROR "Guarded Q4 expert dispatch mismatch: ${fragment}")
  endif()
endforeach()
# Width zero still runs the predictor catch-up. Only complete, uniform
# vector groups train the same C17 controller that chose their width.
foreach(fragment IN ITEMS "LIE_DIAG_QWEN_BATCH_COST_AWARE"
    "cost_aware && vector_mtp && auto_target &&" "!adaptive_second_draft && exec.max_speculative() >= 2"
    "rows[i] = {&r.session->draft_length_, 1u, 0u}" "if (price_vector) {"
    "if (vector_mtp) batch_drafts = 1" "policy.policy = LIE_QWEN_MTP_POLICY_CACHED_VECTOR"
    "batch_drafts = lie_qwen_mtp_batch_choose(" "if (!DraftCatchUpBatch(catchup, error_msg, cache_only))"
    "price_vector && *batch_drafts == 0" "!p.state.speculative && p.chain.size() == 1"
    "total_rows == items.size() * (1u + *batch_drafts)" "lie_qwen_mtp_batch_observe(&policy"
    "lie_qwen_mtp_batch_skip_cycle(owner)" "measurement.owner = nullptr")
  string(FIND "${guarded_engine}" "${fragment}" present)
  if(present LESS 0 OR unguarded_engine MATCHES "LIE_DIAG_QWEN_BATCH_COST_AWARE")
    message(FATAL_ERROR "Vector width pricing lost its qualification guard: ${fragment}")
  endif()
endforeach()
foreach(fragment IN ITEMS "LIE_DIAG_QWEN_BATCH_FILTER" "filter_enabled && vector_mtp && auto_target"
    "!cost_aware && !adaptive_second_draft" "c.filter_vector && count > 1"
    "lie_qwen_pending_filter_greedy(&p.state, p.chain.size(), scores[j])")
  string(FIND "${guarded_engine}" "${fragment}" present)
  string(FIND "${unguarded_engine}" "${fragment}" unexpected)
  if(present LESS 0 OR NOT unexpected LESS 0)
    message(FATAL_ERROR "Vector draft confidence guard mismatch: ${fragment}")
  endif()
endforeach()
foreach(fragment IN ITEMS "lie_g01_draft_confidence(logits_of(i)" "if (items[i].confidence)"
    "ids[0] != ids[3]" "result, words * sizeof(std::int32_t)"
    "lie_qwen_mtp_batch_kv_view(" "if (kv_only) return true;"
    "plan.next_position != session.position_" "item.session->mtp_.lie_residual_absent ||"
    "LIE_DIAG_QWEN_BATCH_KV_ONLY")
  string(FIND "${guarded_batch_tail}" "${fragment}" present)
  string(FIND "${earlier_batch}" "${fragment}" unexpected)
  if(present LESS 0 OR NOT unexpected LESS 0)
    message(FATAL_ERROR "Vector KV-only batch guard mismatch: ${fragment}")
  endif()
endforeach()
foreach(fragment IN ITEMS "if (s.lie_kv_only) return true;" "lie_qwen_mtp_cache_can_export(")
  string(FIND "${guarded_executor}" "${fragment}" present)
  string(FIND "${earlier_executor}" "${fragment}" unexpected)
  if(present LESS 0 OR NOT unexpected LESS 0)
    message(FATAL_ERROR "Vector KV-only executor guard mismatch: ${fragment}")
  endif()
endforeach()
string(FIND "${guarded_engine}"
  "exec.lie_c1_grouped_q4_verify = options.decode_concurrency == 1 && m->HasMtp()"
  q4_verify_admission)
string(FIND "${guarded_executor}"
  "return ForwardBody(session, n, 0, logits != nullptr, speculative,"
  q4_verify_prefix)
string(FIND "${guarded_executor}"
  "!prefill_phase && !download_logits && n >= 2 && n <= 3 && MtpVectorExactPair()"
  q4_verify_target)
if(q4_verify_admission LESS 0 OR q4_verify_prefix LESS 0 OR q4_verify_target LESS 0 OR
   unguarded_engine MATCHES "lie_c1_grouped_q4_verify")
  message(FATAL_ERROR "Grouped Q4 verification must retain its C1 device and phase guards")
endif()
foreach(q2_gate_needle IN ITEMS
    "options_.lie_c1_grouped_q2_gate_verify && speculative"
    "grouped_mtp_q2_gate && native_q2_gate(l.ffn_gate_exps) && native_q2_gate(l.ffn_up_exps)"
    "l.ffn_down_exps.type == GgmlType::kQ2_K && l.ffn_down_exps.cols == 768"
    "RoutedExpertStop::kBeforeGate"
    "RoutedExpertStop::kGateReady")
  string(FIND "${guarded_executor}" "${q2_gate_needle}" q2_gate_offset)
  if(q2_gate_offset LESS 0)
    message(FATAL_ERROR "Grouped Q2 gate lost its original device verifier contract: ${q2_gate_needle}")
  endif()
endforeach()
string(FIND "${guarded_engine}"
  "exec.lie_c1_grouped_q2_gate_verify = c1_text_verifier &&"
  q2_gate_admission)
string(FIND "${guarded_engine}"
  "true, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_GROUPED_GATE\")" q2_gate_default)
if(q2_gate_admission LESS 0 OR q2_gate_default LESS 0 OR
   unguarded_engine MATCHES "lie_c1_grouped_q2_gate_verify")
  message(FATAL_ERROR "Grouped Q2 gate must retain C1 scope, default selection and opt-out")
endif()
foreach(q2_hc_needle IN ITEMS
    "const bool c1_text_verifier = options.decode_concurrency == 1 && m->HasMtp()"
    "!static_cast<bool>(m->vision_ && *m->vision_) && !MtpPromptLookupCandidate()"
    "exec.lie_c1_q2_hc_pair = c1_text_verifier;")
  string(FIND "${guarded_engine}" "${q2_hc_needle}" q2_hc_offset)
  if(q2_hc_offset LESS 0 OR unguarded_engine MATCHES "lie_c1_q2_hc_pair")
    message(FATAL_ERROR "Paired HC default escaped the qualified C1 text verifier")
  endif()
endforeach()
foreach(q2_hc_needle IN ITEMS
    "e->options_.lie_c1_q2_hc_pair = options.lie_c1_q2_hc_pair &&"
    "e->SelectMtpBatchTarget() == MtpBatchTarget::kQ2"
    "const bool qualified_hc_pair = options_.lie_c1_q2_hc_pair &&"
    "n_tokens >= 2 && n_tokens <= 3 && MtpTracePosition() == UINT32_MAX"
    "const bool pair_candidate = exact_verify_pair &&"
    "hc_pair_override < 0 ? qualified_hc_pair : hc_pair_override == 1")
  string(FIND "${guarded_executor}" "${q2_hc_needle}" q2_hc_offset)
  if(q2_hc_offset LESS 0)
    message(FATAL_ERROR "Paired HC default lost its exact Q2 verifier scope or diagnostic override: ${q2_hc_needle}")
  endif()
endforeach()
file(READ "${REPOSITORY}/adapters/gufo.cpp" q2_hc_identity)
if(NOT q2_hc_identity MATCHES "/q2-serial-hc-v1" OR NOT q2_hc_identity MATCHES "/hc-pair-forced-v1")
  message(FATAL_ERROR "Paired HC comparison arms alias SSD state identity")
endif()
string(FIND "${guarded_engine}" "lie_qwen_mtp_length_batch_second_draft_mask(rows.data(), requests.size(), cohort_gate)" depth_call)
string(FIND "${guarded_engine}" "false, std::getenv(\"LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT\")" depth_default)
if(depth_call LESS 0 OR depth_default LESS 0 OR
   unguarded_engine MATCHES "LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT")
  message(FATAL_ERROR "Adaptive second draft escaped its opt-in guarded target")
endif()
foreach(fragment IN ITEMS "lie_qwen_mtp_length_enter_from_batch(&draft_length_"
    "lie_kernel_variant_enabled(false, std::getenv(\"LIE_DIAG_QWEN_Q2_C8_RESUME\"))"
    "draft_length_.concurrency == 8 && depth == 0 && request.max_tokens > 1"
    "model_->executor_->SelectMtpBatchTarget() == rocm::MtpBatchTarget::kQ2) {")
  string(FIND "${guarded_engine}" "${fragment}" present)
  if(present LESS 0 OR unguarded_engine MATCHES "lie_qwen_mtp_length_enter_from_batch")
    message(FATAL_ERROR "C8 resume must stay opt-in on the guarded Q2 route: ${fragment}")
  endif()
endforeach()
if(NOT q2_hc_identity MATCHES "/q2-c8-resume-v1" OR
   NOT q2_hc_identity MATCHES "LIE_DIAG_QWEN_Q2_C8_RESUME")
  message(FATAL_ERROR "Q2 C8 resume must use an isolated SSD identity")
endif()
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
lie_qwen_numerical_identity(ON replay_identity)
if(replay_identity MATCHES "/guarded-batch-" OR NOT replay_identity MATCHES "/mtp-cache-replay-")
  message(FATAL_ERROR "Full predictor replay acquired the guarded decode identity")
endif()
unset(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
lie_qwen_guarded_batch_selection(ON guarded_legacy_exact_down)
if(guarded_legacy_exact_down)
  message(FATAL_ERROR "Legacy exact-down verifier acquired the guarded Rows4 entry")
endif()
unset(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE)
unset(LIE_HIP_ARCHITECTURE)
set(LIE_QWEN_F32_PREFILL_ATTENTION ON)
lie_variant_files(ON ON after after_changed)
lie_qwen_numerical_identity(ON new_identity)
if(old_identity STREQUAL new_identity OR NOT new_identity MATCHES "/attention-f32-")
  message(FATAL_ERROR "Different attention recipes alias SSD checkpoints")
endif()
set(kernel src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp)
string(JSON count LENGTH "${before}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${before}" ${i})
  string(JSON old GET "${before}" "${name}")
  string(JSON new GET "${after}" "${name}")
  if(name STREQUAL kernel)
    if(old STREQUAL new)
      message(FATAL_ERROR "F32 selection did not change attention dispatch")
    endif()
  elseif(NOT old STREQUAL new)
    message(FATAL_ERROR "F32 selection changed an unrelated source: ${name}")
  endif()
endforeach()
string(JSON code GET "${after_changed}" "${kernel}")
if(NOT code MATCHES "LIE F32 prefill attention policy")
  message(FATAL_ERROR "Precision policy is absent from composed source")
endif()
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
string(JSON selected_executor GET "${after_changed}" "${executor}")
if(NOT selected_executor MATCHES "lie_qwen_attention_fused_qkv_select\\(&fused_request\\)" OR
   selected_executor MATCHES "DenseF16Route\\(l.attn_qkv, n_tokens\\)" OR
   NOT selected_executor MATCHES "#include \"lie/qwen_attention.h\"")
  message(FATAL_ERROR "Selected Qwen fused QKV host route is not bound to C17")
endif()
string(FIND "${selected_executor}" "lie_qwen_gated_dense_pre_route(&gated_request)" gated_pre_call)
string(FIND "${selected_executor}" "lie_qwen_gated_dense_activation_route(&gated_request)" gated_activation_call)
string(FIND "${selected_executor}" "if (n_tokens >= 96 && n_tokens <= options_.max_batch && down != nullptr" old_gated_pair)
if(gated_pre_call LESS 0 OR gated_activation_call LESS 0 OR NOT old_gated_pair LESS 0)
  message(FATAL_ERROR "Selected Qwen GatedDense host route is not bound to C17")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON OFF format_only format_only_changed)
string(JSON format_executor GET "${format_only_changed}" "${executor}")
if(format_executor MATCHES "lie_qwen_attention_fused_qkv_select")
  message(FATAL_ERROR "Format-only Qwen source acquired the selected QKV route")
endif()
if(format_executor MATCHES "lie_qwen_gated_dense_pre_route" OR
   format_executor MATCHES "lie_qwen_gated_dense_activation_route")
  message(FATAL_ERROR "Format-only Qwen source acquired the selected GatedDense route")
endif()
lie_variant_files(OFF OFF control control_changed)
file(READ "${REPOSITORY}/third_party/gufo-source.json" manifest)
string(JSON pristine GET "${manifest}" files)
if(NOT control STREQUAL pristine)
  message(FATAL_ERROR "Independent upstream control was modified")
endif()
unset(LIE_QWEN_Q2_OPTIMIZED)
set(LIE_HIP_ARCHITECTURE gfx1151)
lie_qwen_f32_head_pair_selection(ON pair)
lie_qwen_numerical_identity(ON paired_identity)
lie_variant_files(ON ON paired paired_changed)
string(JSON paired_executor GET "${paired_changed}" "${executor}")
string(JSON paired_engine GET "${paired_changed}" "${engine}")
string(FIND "${paired_engine}"
  "exec.lie_c1_f16_stack = options.decode_concurrency == 1 && !m->HasMtp() &&\n            !static_cast<bool>(m->vision_ && *m->vision_);"
  ar_quad_owner_gate)
string(FIND "${paired_executor}"
  "const bool antirez_attention = antirez_q2 ||\n      (l.ffn_gate_exps.type == GgmlType::kQ4_K &&\n       l.ffn_up_exps.type == GgmlType::kQ4_K &&\n       l.ffn_down_exps.type == GgmlType::kMXFP4);"
  ar_quad_weight_gate)
if(ar_quad_owner_gate LESS 0 OR ar_quad_weight_gate LESS 0)
  message(FATAL_ERROR "Release quad AR requires C1 text and the exact Antirez layouts")
endif()
string(JSON paired_executor_header GET "${paired_changed}" src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
string(FIND "${paired_engine}"
  "if (options.decode_concurrency == 8 && options.max_context == 16384 &&\n            exec.max_batch == 2048 && !(m->vision_ && *m->vision_)) {"
  c8_q4_owner)
foreach(binding IN ITEMS
    "return layers.size() == 48 &&"
    "layer.ffn_gate_exps.type == gate && layer.ffn_up_exps.type == gate &&"
    "layer.ffn_down_exps.type == down"
    "const bool q4 = matches(core::GgmlType::kQ4_K, core::GgmlType::kMXFP4)"
    "const bool q2 = matches(core::GgmlType::kIQ2_XXS, core::GgmlType::kQ2_K)"
    "exec.lie_c8_q4_f32_prefill = q4 && lie_kernel_variant_enabled(automatic_c8, c8_setting)"
    "exec.lie_c8_q2_f32_dense = q2 && lie_kernel_variant_enabled(\n              false, std::getenv(\"LIE_DIAG_QWEN_Q2_C8_F32_PREFILL\"))"
    "exec.lie_c8_f32_sparse = (q2 || q4) && lie_kernel_variant_enabled(\n              false, std::getenv(\"LIE_DIAG_QWEN_C8_F32_SPARSE\"))")
  string(FIND "${paired_engine}" "${binding}" has_c8_binding)
  if(has_c8_binding LESS 0)
    message(FATAL_ERROR "Missing C8 prefill admission ${binding}")
  endif()
endforeach()
string(FIND "${paired_executor}"
  "(options_.lie_c1_text_prefill ||\n       lie_qwen_attention_c8_cold_prefill(&f32_request, s.lie_isolated_prefill,\n           options_.lie_c8_q2_f32_dense && antirez_q2, options_.lie_c8_f32_sparse) ||\n       (options_.lie_c8_q4_f32_prefill &&\n        (!options_.lie_c8_q4_f32_automatic || s.lie_isolated_prefill) &&\n        lie_qwen_attention_q4_c8_dense_prefill(&f32_request, antirez_attention && !antirez_q2)))"
  c8_q4_prompt)
string(REGEX MATCHALL "options_\\.lie_c8_q4_f32_prefill" c8_q4_consumers "${paired_executor}")
list(LENGTH c8_q4_consumers c8_q4_count)
string(JSON paired_ngram GET "${paired_changed}" src/models/qwen38_flash_next/ngram.hpp)
string(FIND "${paired_engine}"
  "const auto* c8_setting = std::getenv(\"LIE_DIAG_QWEN_Q4_C8_F32_PREFILL\");\n        bool automatic_c8 = false;\n#ifdef LIE_GUFO_ISOLATED_PREFILL\n        automatic_c8 = !c8_setting && m->ngram_ && m->ngram_->LieReusedBacking();"
  c8_q4_backing)
if(c8_q4_backing LESS 0 OR NOT paired_ngram MATCHES "lie_reused_backing_\\{false\\}" OR
   NOT paired_executor_header MATCHES "lie_isolated_prefill\\{false\\}" OR
   c8_q4_owner LESS 0 OR c8_q4_prompt LESS 0 OR NOT c8_q4_count EQUAL 1 OR
   NOT paired_executor_header MATCHES "lie_c8_q4_f32_prefill\\{false\\}" OR
   guarded_engine MATCHES "LIE_DIAG_QWEN_Q4_C8_F32_PREFILL" OR
   selected_executor MATCHES "lie_c8_q4_f32_prefill")
  message(FATAL_ERROR "Automatic C8 Q4 F32 requires reused backing and isolated target prefill")
endif()
string(FIND "${paired_engine}"
  "exec.lie_c1_text_prefill = options.decode_concurrency == 1 &&\n            !static_cast<bool>(m->vision_ && *m->vision_);"
  text_owner_gate)
string(FIND "${paired_executor}"
  "prefill_phase && ordinary_indexer_prefill && antirez_attention &&\n      lie_gufo::activation_observer == nullptr"
  text_phase_gate)
string(FIND "${paired_executor}" "lie_qwen_attention_model_request f32_request{" pp_begin)
string(FIND "${paired_executor}" "submitted = launch(&f32_plan, s_.q" pp_first_launch)
string(FIND "${paired_executor}" "lie_hip_qwen_attention_head_quad_dense_dpp;" pp_end)
if(text_owner_gate LESS 0 OR text_phase_gate LESS 0 OR pp_begin LESS 0 OR
   pp_first_launch LESS pp_begin OR pp_end LESS pp_first_launch OR
   NOT paired_executor_header MATCHES "lie_c1_text_prefill\\{false\\}" OR
   paired_engine MATCHES "LIE_DIAG_QWEN_MTP_C1_F32_PREFILL" OR
   paired_executor MATCHES "MtpF32Prefill|mtp_f32_prefill" OR
   guarded_engine MATCHES "lie_c1_text_prefill" OR selected_executor MATCHES "lie_c1_text_prefill")
  message(FATAL_ERROR "Halo F32 must use the C1 text owner independently of MTP availability")
endif()
math(EXPR pp_length "${pp_end} - ${pp_begin}")
string(SUBSTRING "${paired_executor}" ${pp_begin} ${pp_length} pp_dispatch)
if(pp_dispatch MATCHES "mtp_enabled|HasMtp|lie_c1_f16_stack|[Mm][Tt][Pp]_")
  message(FATAL_ERROR "Prompt attention consulted a decoder option")
endif()
foreach(fragment
    "const bool project_conv_requested = mode == ForwardMode::kDecode && !prefill_phase &&"
    "!speculative && !session.mtp_enabled_ && n == 1 &&"
    "!project_conv_override && !model_->layers().empty()"
    "lie_qwen_ssm_project_conv_model_default(start_pos, session.max_context_,"
    "std::uint64_t{project_conv_requested} << 55")
  string(FIND "${paired_executor}" "${fragment}" ssm_wide_binding)
  if(ssm_wide_binding LESS 0)
    message(FATAL_ERROR "C1 SSM dispatch lost ${fragment}")
  endif()
endforeach()
string(REGEX MATCHALL "ForwardBody\\(session,[^;]*sparse, start_pos, project_conv_requested,"
  ssm_graph_calls "${paired_executor}")
list(LENGTH ssm_graph_calls ssm_graph_count)
if(NOT ssm_graph_count EQUAL 2)
  message(FATAL_ERROR "C1 SSM dispatch must reach both captured trunk bodies")
endif()
if(selected_executor MATCHES "lie_qwen_ssm_project_conv_model_default")
  message(FATAL_ERROR "The unqualified provider acquired the Q2 SSM route")
endif()
foreach(fragment "LIE_DIAG_QWEN_C1_EXPERT_INPUT_SHARE"
    "lie_qwen_moe_input_reuse_default(start_pos, attention_antirez_q2)"
    "lie_qwen_moe_input_reuse_graph_key(gate_pack_key, expert_input_reuse_requested)"
    "if (expert_input_reuse_requested && expert_stop"
    "input_loan = {shared_input, packed}"
    "packed = input_loan->alternate;"
    "input_loan ? &input_loan->activation : nullptr")
  string(FIND "${paired_executor}" "${fragment}" expert_input_binding)
  if(expert_input_binding LESS 0)
    message(FATAL_ERROR "C1 expert input reuse lost ${fragment}")
  endif()
endforeach()
string(REGEX MATCHALL "ForwardBody\\(session,[^;]*routed_gate_pack_requested,[ \n]+expert_input_reuse_requested\\)"
  expert_input_graph_calls "${paired_executor}")
list(LENGTH expert_input_graph_calls expert_input_graph_count)
if(NOT expert_input_graph_count EQUAL 2)
  message(FATAL_ERROR "C1 expert input reuse must reach both captured trunk bodies")
endif()
if(selected_executor MATCHES "LIE_DIAG_QWEN_C1_EXPERT_INPUT_SHARE")
  message(FATAL_ERROR "The unqualified provider acquired the C1 expert input handoff")
endif()
string(FIND "${paired_executor}" "lie_qwen_attention_f32_compact_default_heads(f32_request.start_pos, antirez_q2)" compact_default)
string(FIND "${paired_executor}" "!compact_quad_override.has_value() && compact_triple && default_compact_heads == 6" six_default)
string(FIND "${paired_executor}" "bitmap_32k_override.value_or(antirez_q2)" extended_bitmap)
string(FIND "${paired_executor}"
  "auto launch = lie_qwen_attention_f32_bitmap_dpp_select(&f32_request, antirez_q2)\n          ? lie_hip_qwen_attention_head_triple_bitmap_dpp\n          : lie_hip_qwen_attention_head_triple;"
  ordered_bitmap)
if(ordered_bitmap LESS 0)
  message(FATAL_ERROR "The C1 sparse bitmap selector lost the Q2 binding or the original fallback")
endif()
string(FIND "${paired_executor}"
  "antirez_attention && !antirez_q2 && lie_qwen_attention_grouped_softmax_default(&f32_request, false)"
  q4_readlane_default)
if(q4_readlane_default LESS 0 OR selected_executor MATCHES "lie_qwen_attention_grouped_softmax_default")
  message(FATAL_ERROR "The qualified Q4 readlane default lost its model binding")
endif()
string(FIND "${paired_executor}"
  "if (antirez_attention && !antirez_q2 && finalize_quad)\n          launch = lie_hip_qwen_attention_head_quad_finalize;"
  q4_quad_finalize)
string(FIND "${paired_executor}"
  "antirez_attention && !antirez_q2 && lie_qwen_attention_q4_quad_finalize_default(&f32_request),"
  q4_quad_default)
if(q4_quad_finalize LESS 0 OR q4_quad_default LESS 0 OR
   NOT paired_executor MATCHES "quad_finalize_override = std::getenv\\(\"LIE_DIAG_F32_HEAD_QUAD_FINALIZE\"\\)" OR
   selected_executor MATCHES "lie_hip_qwen_attention_head_quad_finalize")
  message(FATAL_ERROR "The four-head finalization route lost its qualified Q4 binding or override")
endif()
string(FIND "${paired_executor}"
  "if (antirez_q2 && finalize_six) {\n          launch = lie_qwen_attention_q2_wave_keys_default(&f32_request)\n              ? lie_hip_qwen_attention_head_six_finalize_wave_keys\n              : lie_hip_qwen_attention_head_six_finalize;\n        } else {\n          launch = lie_hip_qwen_attention_head_six_compact;"
  q2_six_finalize)
string(FIND "${paired_executor}"
  "antirez_q2 && lie_qwen_attention_grouped_softmax_default(&f32_request, true),"
  q2_six_default)
if(q2_six_finalize LESS 0 OR q2_six_default LESS 0 OR
   NOT paired_executor MATCHES "finalize_override = std::getenv\\(\"LIE_DIAG_F32_HEAD_SIX_FINALIZE\"\\)" OR
   selected_executor MATCHES "lie_hip_qwen_attention_head_six_finalize")
  message(FATAL_ERROR "The six-head finalization route lost its Q2-only model binding or override")
endif()
string(FIND "${paired_executor}" "lie_qwen_hc_up_pack_graph_key(trunk_key, hc_pack_requested)" hc_pack_key)
string(REGEX MATCHALL "error_msg, (false|greedy_output), hc_pack_requested" hc_pack_calls "${paired_executor}")
list(LENGTH hc_pack_calls hc_pack_call_count)
string(REGEX MATCHALL "error_msg, (false|greedy_output), hc_pack_requested, partition" partition_calls "${paired_executor}")
list(LENGTH partition_calls partition_call_count)
if(NOT partition_call_count EQUAL 2 OR
   NOT paired_executor MATCHES "lie_qwen_indexer_partition_capture_key" OR
   NOT paired_executor MATCHES "partition_plan.publish_word_scan = partition && partition_plan.publish_ordered &&" OR
   NOT paired_executor MATCHES "lie_kernel_variant_enabled\\(composed_window && attention_antirez_q4, partition_word_scan_override\\)" OR
   NOT paired_executor MATCHES "partition_word_scan_override = std::getenv\\(\"LIE_DIAG_QWEN_C1_INDEXER_WORD_SCAN\"\\)" OR
   selected_executor MATCHES "lie_qwen_indexer_partition_capture_key" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_select_partitioned" OR
   NOT paired_executor MATCHES "!partition && !native_ordered && t0 < n_tokens" OR
   NOT paired_executor MATCHES "partition_override = std::getenv\\(\"LIE_DIAG_QWEN_INDEXER_PARTITION_C1\"\\)" OR
   NOT paired_executor MATCHES "lie_kernel_variant_enabled\\(false, partition_override\\)" OR
   selected_executor MATCHES "lie_hip_qwen_attention_select_partitioned")
  message(FATAL_ERROR "C1 partitioned indexer lost its opt-in route or separate captures")
endif()
string(REGEX MATCHALL "hc_pack_requested, partition, compact_decode" compact_decode_calls "${paired_executor}")
list(LENGTH compact_decode_calls compact_decode_call_count)
if(NOT compact_decode_call_count EQUAL 2 OR
   NOT paired_executor MATCHES "lie_qwen_attention_compact_decode_graph_key" OR
   NOT paired_executor MATCHES "lie_qwen_attention_compact_decode_plan_make" OR
   NOT paired_executor MATCHES "composed_window && lie_qwen_attention_composed_decode_plan_make" OR
   NOT paired_executor MATCHES "attention_antirez_q2, &partition_plan, &compact_decode_plan" OR
   NOT paired_executor MATCHES "composed_window = !partition_override && !compact_override &&[\n ]+!paired_compact_override && !ordered_override" OR
   NOT paired_executor MATCHES "LIE_DIAG_QWEN_ATTENTION_PAIRED_COMPACT_SPLITS_C1" OR
   NOT paired_executor MATCHES "true, sparse, paired_compact_enabled" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_compact_decode" OR
   NOT paired_executor MATCHES "lie_qwen_attention_ordered_decode_graph_key" OR
   NOT paired_executor MATCHES "lie_qwen_attention_compact_paired_default\\(start_pos, session.max_context_\\)" OR
   NOT paired_executor MATCHES "native_ordered_default = attention_antirez_q4 && !partition &&[\n ]+paired_compact_default && paired_compact_enabled" OR
   paired_executor MATCHES "native_ordered_default = antirez_q4" OR
   NOT paired_executor MATCHES "compact_decode && lie_kernel_variant_enabled\\(native_ordered_default, ordered_override\\)" OR
   NOT paired_executor MATCHES "lie_qwen_attention_ordered_decode_bind" OR
   NOT paired_executor MATCHES "lie_qwen_attention_native_ordered_decode_bind" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_select_native_ordered" OR
   NOT paired_executor MATCHES "ordered_override = std::getenv\\(\"LIE_DIAG_QWEN_C1_INDEXER_ORDERED_MASK\"\\)" OR
   NOT paired_executor MATCHES "std::getenv\\(\"LIE_DIAG_QWEN_ATTENTION_COMPACT_SPLITS_C1\"\\)" OR
   NOT paired_executor MATCHES "lie_qwen_attention_compact_decode_default\\(start_pos\\), compact_override" OR
   selected_executor MATCHES "lie_hip_qwen_attention_compact_decode|lie_hip_qwen_attention_select_native_ordered")
  message(FATAL_ERROR "C1 compact attention lost its opt-in route or separate captures")
endif()
string(FIND "${paired_executor}" "const bool short_allocation = f32_request.context_capacity == 4096u;" dense_short)
string(FIND "${paired_executor}" "const bool full_allocation = f32_request.context_capacity == 262273u;" dense_full)
string(FIND "${paired_executor}" "const bool short_dense = short_allocation &&\n          lie_kernel_variant_enabled(true, dense_ar_override);" dense_ar_guard)
string(FIND "${paired_executor}" "const bool full_dense = full_allocation &&\n          lie_kernel_variant_enabled(false, dense_long_ar_override);" dense_full_diagnostic)
string(FIND "${paired_executor}" "lie_kernel_variant_enabled(short_dense || full_dense, dense_override);" dense_default)
string(FIND "${paired_executor}" "(short_allocation || full_dense)" dense_full_guard)
string(FIND "${paired_executor}" "const bool full_tiles = short_dense &&" full_tiles_guard)
string(FIND "${paired_executor}" "lie_kernel_variant_enabled(true, full_tiles_override)" full_tiles_default)
string(FIND "${paired_executor}" "const bool dense_dpp = full_tiles && lie_kernel_variant_enabled(true, dense_dpp_override);" dense_dpp_default)
string(FIND "${paired_executor}" "        if (dense_dpp)\n          launch = lie_hip_qwen_attention_head_triple_dense_dpp;\n      }\n      static const char* dense_quad_override = std::getenv(\"LIE_DIAG_F32_DENSE_DPP_QUAD\");\n      static const char* release_quad_override = std::getenv(\"LIE_DIAG_F32_LONG_QUAD\");\n      if (lie_kernel_variant_enabled(true, dense_quad_override) &&\n          lie_qwen_attention_f32_quad_select(&f32_request, dense_finalized && dense_dpp,\n              antirez_attention && options_.lie_c1_text_prefill,\n              release_quad_override, &f32_plan)) {\n"
  dense_quad_gate)
string(FIND "${paired_executor}" "release_quad_override, &f32_plan)) {\n        static const char* score_prefetch_override = std::getenv(\"LIE_DIAG_F32_SCORE_PREFETCH\");\n        static const char* softmax_dpp_override = std::getenv(\"LIE_DIAG_F32_SOFTMAX_DPP\");\n        const bool key_prefetch = short_allocation && antirez_attention &&\n            options_.lie_c1_text_prefill && lie_kernel_variant_enabled(\n                LIE_QWEN_ANTIREZ_AR_KEY_PREFETCH, std::getenv(\"LIE_DIAG_F32_AR_KEY_PREFETCH\"));\n        const auto base_variant = lie_qwen_attention_f32_quad_variant(\n            key_prefetch, antirez_q2, score_prefetch_override, softmax_dpp_override);\n        static const char* scatter_override = std::getenv(\"LIE_DIAG_F32_SCORE_SCATTER\");\n        const auto variant = lie_qwen_attention_f32_quad_scores(\n            base_variant, key_prefetch, scatter_override);\n        launch = variant == LIE_QWEN_QUAD_SCATTER_AR ? lie_hip_qwen_attention_head_quad_scatter_ar\n               : variant == LIE_QWEN_QUAD_SCATTER_PREFETCH ? lie_hip_qwen_attention_head_quad_scatter_prefetch\n               : variant == LIE_QWEN_QUAD_SOFTMAX_DPP ? lie_hip_qwen_attention_head_quad_softmax_dpp\n               : variant == LIE_QWEN_QUAD_SCORE_PREFETCH ? lie_hip_qwen_attention_head_quad_score_prefetch\n               : lie_hip_qwen_attention_head_quad_dense_dpp;"
  score_prefetch_gate)
if(dense_short LESS 0 OR dense_full LESS 0 OR dense_ar_guard LESS 0 OR dense_full_diagnostic LESS 0 OR
   dense_default LESS 0 OR dense_full_guard LESS 0 OR
   full_tiles_guard LESS 0 OR full_tiles_default LESS 0 OR dense_dpp_default LESS 0 OR
   dense_quad_gate LESS 0 OR score_prefetch_gate LESS 0 OR
   selected_executor MATCHES "lie_hip_qwen_attention_head_quad_(score_prefetch|softmax_dpp|scatter_ar|scatter_prefetch)" OR
   NOT paired_executor MATCHES "full_tiles \\? lie_hip_qwen_attention_head_triple_dense_full_tiles" OR
   NOT paired_executor MATCHES "dense_finalized && !mask && !f32_request.start_pos")
  message(FATAL_ERROR "Dense F32 must stay scoped to the first qualified allocation chunk")
endif()
string(REGEX MATCHALL "hc_pack_requested, partition, compact_decode,[\n ]+attention_pack_requested" merge_calls "${paired_executor}")
list(LENGTH merge_calls merge_call_count)
if(NOT merge_call_count EQUAL 2 OR
   NOT paired_executor MATCHES "lie_qwen_attention_q8_merge_graph_key" OR
   NOT paired_executor MATCHES "lie_qwen_attention_q8_merge_plan_make" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_q8_merge" OR
   NOT paired_executor MATCHES "lie_qwen_attention_q8_merge_default" OR
   NOT paired_executor MATCHES "std::getenv\\(\"LIE_DIAG_QWEN_C1_ATTENTION_Q8_MERGE\"\\)" OR
   selected_executor MATCHES "lie_hip_qwen_attention_q8_merge")
  message(FATAL_ERROR "C1 Q8 attention merge lost its shared route or graph separation")
endif()
if(NOT pair OR NOT paired_identity MATCHES "/f32-head-pair-" OR
   NOT paired_executor MATCHES "lie_qwen_attention_f32_prefill_compact_model_route" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_head_triple" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_head_triple_compact" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_head_quad_compact" OR
   NOT paired_executor MATCHES "readlane_override = std::getenv\\(\"LIE_DIAG_F32_HEAD_QUAD_READLANE\"\\)" OR
   NOT paired_executor MATCHES "launch = readlane \\? lie_hip_qwen_attention_head_quad_readlane" OR
   NOT paired_executor MATCHES "LIE_DIAG_F32_HEAD_QUAD_COMPACT" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_head_six_compact" OR
   NOT paired_executor MATCHES "LIE_DIAG_F32_HEAD_SIX_COMPACT" OR
   compact_default LESS 0 OR six_default LESS 0 OR extended_bitmap LESS 0 OR
   hc_pack_key LESS 0 OR NOT hc_pack_call_count EQUAL 2 OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_head_pair_compact" OR
   NOT paired_executor MATCHES "lie_hip_qwen_attention_head_pair" OR
   selected_executor MATCHES "lie_hip_qwen_attention_head_pair" OR
   NOT paired_executor MATCHES "rocm::Attention")
  message(FATAL_ERROR "F32 head-pair lost its qualified guard, source identity or fallback")
endif()
set(LIE_QWEN_C1_F16_STACK_SCREEN ON)
lie_qwen_f32_head_pair_selection(ON screen_pair)
unset(LIE_QWEN_C1_F16_STACK_SCREEN)
set(LIE_HIP_ARCHITECTURE gfx1150)
lie_qwen_f32_head_pair_selection(ON point_pair)
lie_variant_files(ON ON point point_changed)
string(JSON point_engine GET "${point_changed}" "${engine}")
string(JSON point_api GET "${point_changed}" src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
string(JSON point_executor GET "${point_changed}" "${executor}")
assert_decode_seeded(point_executor)
lie_qwen_point_f32_identity(ON point_id)
lie_qwen_numerical_identity(ON point_identity)
lie_qwen_point_f32_identity(OFF upstream_point_id)
if(NOT point_id OR upstream_point_id OR NOT point_identity MATCHES "/point-f32-${point_id}" OR
   paired_identity MATCHES "/point-f32-" OR paired_executor MATCHES "lie_qwen_point_f32_plan")
  message(FATAL_ERROR "Point F32 identity or provider isolation failed")
endif()
foreach(fragment IN ITEMS "lie_qwen_point_f32_plan(" "lie_hip_qwen_point_f32("
    "!point_ar || !ordinary_indexer_prefill || !prefill_phase || split"
    "lie_gufo::activation_observer || !project_output" "!session.mtp_enabled_)) {"
    "rocm::Attention(" "SigmoidMul(s_.ctx, s_.attn_gate")
  string(FIND "${point_executor}" "${fragment}" present)
  if(present LESS 0)
    message(FATAL_ERROR "Point F32 scope or fallback missing: ${fragment}")
  endif()
endforeach()
# The UD first block is guaranteed dense. Keep the sparse fallback in its
# original provider path and preserve the three-head F32 reduction order.
file(READ "${REPOSITORY}/kernels/hip/qwen_flash/attention_point.hip" point_binding)
foreach(fragment IN ITEMS "hipLaunchKernelGGL(AttentionPointDenseFullTiles,"
    "plan->sparse" "plan->heads_per_block != 3" "plan->launch.y != 2048"
    "#define LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT 1"
    "#define LIE_QWEN_ATTENTION_GROUP_FULL_TILES 1"
    "#include \"attention_scalar_head_triple_body.inc\"")
  string(FIND "${point_binding}" "${fragment}" present)
  if(present LESS 0)
    message(FATAL_ERROR "Point dense F32 binding missing ${fragment}")
  endif()
endforeach()
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
lie_qwen_point_f32_identity(ON point_wmma_id)
set(LIE_QWEN_F32_PREFILL_ATTENTION ON)
if(point_wmma_id OR NOT point_api MATCHES "bool point_ar = false")
  message(FATAL_ERROR "Half control or draft entered Point F32 selection")
endif()
# A disabled diagnostic still needs a declaration at compile time. Keep
# the shared draft-vocabulary fallback usable without the Halo batch API.
foreach(fragment IN ITEMS "SelectMtpBatchTarget(" "LIE_DIAG_QWEN_Q2_C8_PENDING_HEAD")
  string(FIND "${guarded_engine}" "${fragment}" halo_use)
  string(FIND "${point_engine}" "${fragment}" point_use)
  string(FIND "${point_api}" "${fragment}" point_declaration)
  if(halo_use LESS 0 OR NOT point_use LESS 0 OR NOT point_declaration LESS 0)
    message(FATAL_ERROR "Wrong guarded Q2 batch dependency: ${fragment}")
  endif()
endforeach()
string(FIND "${point_engine}" "if(!DraftCatchUp(parent,true,error_msg,nullptr))return false;" point_catchup)
if(point_catchup LESS 0)
  message(FATAL_ERROR "Point lost eager draft head completion")
endif()
set(LIE_HIP_ARCHITECTURE gfx1151)
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
lie_qwen_f32_head_pair_selection(ON wmma_pair)
lie_qwen_f32_head_pair_selection(OFF pristine_pair)
if(screen_pair OR point_pair OR wmma_pair OR pristine_pair)
  message(FATAL_ERROR "Unqualified builds acquired the F32 head-pair route")
endif()
message(STATUS "F32 prefill selection and SSD isolation PASS; NOT-INFERENCE")
