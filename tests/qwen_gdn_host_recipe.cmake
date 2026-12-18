# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Pinned source composition only; no HIP discovery, model or GPU use.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(batch src/models/qwen38_flash_next/kernels/rocm/batch.cpp)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_HIP_ARCHITECTURE gfx1151)
lie_qwen_numerical_identity(ON native_identity)
if(NOT native_identity MATCHES "/q2-native-gdn-")
  message(FATAL_ERROR "Native Q2 GDN selection lost its checkpoint identity")
endif()
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON batch_code GET "${changed}" "${batch}")
string(JSON engine_code GET "${changed}" "src/models/qwen38_flash_next/engine.cpp")
file(READ "${REPOSITORY}/adapters/gufo.cpp" adapter)
# The 2K final call of a wider allocation can take either C8 diagnostic path.
# The two bits must remain distinct in checkpoint identity at that capacity.
foreach(guard "full_prompt=LIE_QWEN_Q2_OPTIMIZED && m->runtime->chunk>=2048;"
              "c1_q2_prompt=q2_prompt && m->runtime->width==1;"
              "c8_q2_prompt=q2_prompt && m->runtime->width==8;"
              "m->runtime->drafts,target_policy,grouped_target?"
              "extend_default=lie_qwen_q2_mtp_12k_default("
              "release_first=lie_qwen_q2_mtp_first_enabled(\n                extend_default,short_hc,std::getenv(LIE_QWEN_Q2_FIRST_ENV))"
              "lie_qwen_q2_mtp_limit(extend_default,\n                std::getenv(LIE_QWEN_Q2_PANEL_12K_ENV),std::getenv(LIE_QWEN_Q2_32K_ENV))"
              "lie_qwen_q2_mtp_limit(extend_default,\n                std::getenv(LIE_QWEN_Q2_HC_12K_ENV),std::getenv(LIE_QWEN_Q2_32K_ENV))"
              "c8_default=c8_q2_prompt && share_target && lie_qwen_q2_mtp_c8_default("
              "m->runtime->width,m->runtime->model->MaxContext(),m->runtime->chunk,m->runtime->vision_admitted)"
              "c8_panel=c8_q2_prompt &&\n                lie_kernel_variant_enabled(c8_default,std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16\"))"
              "c8_hc=c8_q2_prompt &&\n                lie_kernel_variant_enabled(c8_default,std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_C8_HC\"))"
              "c8_panel?\"/q2-c8-panel16-v1\"" "c8_hc?\"/q2-c8-hc-v1\"")
  string(FIND "${adapter}" "${guard}" at)
  if(at LESS 0)
    message(FATAL_ERROR "C8 MTP checkpoint identity lost ${guard}")
  endif()
endforeach()
foreach(guard "exec.lie_c1_q2_native_gdn = LIE_QWEN_F32_HEAD_PAIR_ENABLED &&\n            options.decode_concurrency == 1 && !static_cast<bool>(m->vision_ && *m->vision_)"
              "exec.lie_c1_q2_mtp_gdn_panel16 = options.decode_concurrency == 1 &&"
              "lie_kernel_variant_enabled(true, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_GDN_PANEL16\"))")
  string(FIND "${engine_code}" "${guard}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Q2 MTP Panel16 selection lost the guard ${guard}")
  endif()
endforeach()
foreach(guard "exec.lie_c1_q2_mtp_prefill_hc = options.decode_concurrency == 1 &&"
              "exec.lie_c1_q2_mtp_short_hc = exec.lie_c1_q2_mtp_prefill_hc &&\n            lie_kernel_variant_enabled(true, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_SHORT_HC\"))"
              "const bool extend_default = lie_qwen_q2_mtp_12k_default("
              "exec.lie_c1_q2_mtp_release_first_hc = lie_qwen_q2_mtp_first_enabled(\n            extend_default, exec.lie_c1_q2_mtp_short_hc, std::getenv(LIE_QWEN_Q2_FIRST_ENV));"
              "exec.lie_c1_q2_mtp_panel_limit = lie_qwen_q2_mtp_limit(extend_default,\n            std::getenv(LIE_QWEN_Q2_PANEL_12K_ENV), std::getenv(LIE_QWEN_Q2_32K_ENV));"
              "exec.lie_c1_q2_mtp_hc_limit = lie_qwen_q2_mtp_limit(extend_default,\n            std::getenv(LIE_QWEN_Q2_HC_12K_ENV), std::getenv(LIE_QWEN_Q2_32K_ENV));"
              "const bool c8_default = lie_qwen_q2_mtp_c8_default("
              "exec.lie_q2_verify_gdn_pair = lie_kernel_variant_enabled(\n            c8_default, std::getenv(\"LIE_DIAG_QWEN_GDN_PAIR\"))"
              "exec.lie_q2_verify_gdn_narrow = c8_default && exec.lie_q2_verify_gdn_pair &&\n            lie_kernel_variant_enabled(false, std::getenv(\"LIE_DIAG_QWEN_GDN_NARROW\"))"
              "exec.lie_q2_verify_hc_up = lie_kernel_variant_enabled(\n            c8_default, std::getenv(\"LIE_DIAG_QWEN_BATCH_HC_UP\"))"
              "options.decode_concurrency, options.max_context, options.lie_prefill_capacity,"
              "static_cast<bool>(m->vision_ && *m->vision_));"
              "exec.lie_c8_q2_mtp_gdn_panel16 = options.decode_concurrency == 8 &&\n            lie_kernel_variant_enabled(c8_default, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16\"))"
              "exec.lie_c8_q2_mtp_prefill_hc = options.decode_concurrency == 8 &&\n            lie_kernel_variant_enabled(c8_default, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_C8_HC\"))"
              "lie_kernel_variant_enabled(true, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_PREFILL_HC\"))")
  string(FIND "${engine_code}" "${guard}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Q2 MTP prefill HC selection lost ${guard}")
  endif()
endforeach()
string(REGEX MATCHALL "lie_qwen_gdn_host_route_make\\(" calls "${code}")
list(LENGTH calls count)
if(NOT count EQUAL 1)
  message(FATAL_ERROR "Selected GDN host route count changed")
endif()
foreach(fragment "gdn_route.probe_convolved_f16" "DenseF16Route(l.ssm_in, n_tokens)"
                 "native_q2_gdn = !gdn_window8 && lie_qwen_ssm_q2_native_chunk(\n        options_.lie_c1_q2_native_gdn, q2_panel, start_pos, n, session.max_context_) &&\n        Q4PrefillPlan(true).fused_gdn"
                 "profile_panel_gdn || native_q2_gdn, panel_gdn_override"
                 "gdn_route.tiled && !half_output ? s_.x_q8t : nullptr"
                 "gdn_route.row_split"
                 "gdn_route.output == LIE_QWEN_GDN_OUTPUT_SKIP"
                 "gdn_route.output == LIE_QWEN_GDN_OUTPUT_HALF"
                 "gdn_route.output == LIE_QWEN_GDN_OUTPUT_Q8"
                 "GatedDeltaNet(" "DenseF16SsmGemm(" "DenseF16Gemm(" "W8A8Gemm("
                 "q4_fixed_prefill_position = start_pos == 0"
                 "allow_q4_fixed_continuation && start_pos <= 6144"
                 "const bool optimized_prompt = prefill_phase && !speculative &&"
                 "(!session.mtp_enabled_ || share_mtp_prompt)"
                 "options_.lie_c1_q2_mtp_prefill_hc && share_mtp_prompt"
                 "lie_qwen_q2_mtp_c8_prompt(options_.lie_c8_q2_mtp_prefill_hc, share_mtp_prompt,\n            start_pos, n, session.max_context_) ||"
                 "lie_qwen_q2_mtp_c8_prompt(options_.lie_c8_q2_mtp_gdn_panel16,\n        share_mtp_prompt, start_pos, n, session.max_context_)"
                 "lie_qwen_hc_moe_half_resume_mtp_default(start_pos, n, session.max_context_) ||"
                 "lie_qwen_q2_mtp_short_hc(options_.lie_c1_q2_mtp_short_hc, start_pos, n, session.max_context_) ||"
                 "lie_qwen_q2_mtp_release_first(options_.lie_c1_q2_mtp_release_first_hc, start_pos, n, session.max_context_) ||"
                 "true, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_LATE_HC\")"
                 "q2_mtp_late_hc && (lie_qwen_q2_mtp_later_full_chunk(start_pos, n, session.max_context_) ||\n              lie_qwen_q2_mtp_continuation(options_.lie_c1_q2_mtp_hc_limit, start_pos, n, session.max_context_))"
                 "retain_q2_residual && !speculative && !correction_hidden"
                 "enable_packed_ssm && optimized_prompt && q4_fixed_prefill_position"
                 "true, std::getenv(\"LIE_DIAG_QWEN_Q2_GDN_PANEL16\")"
                 "const bool q2_mtp_panel = options_.lie_c1_q2_mtp_gdn_panel16 &&\n        share_mtp_prompt &&"
                 "((start_pos == 0 && (session.max_context_ == 4096 || session.max_context_ == 262273)) ||\n         (start_pos == 2048 && session.max_context_ == 262273) ||"
                 "true, std::getenv(\"LIE_DIAG_QWEN_Q2_MTP_LATE_PANEL16\")"
                 "q2_mtp_late_panel && (lie_qwen_q2_mtp_later_full_chunk(start_pos, n, session.max_context_) ||\n              lie_qwen_q2_mtp_continuation(options_.lie_c1_q2_mtp_panel_limit, start_pos, n, session.max_context_))"
                 "((start_pos <= 6144 && start_pos % 2048 == 0) || q2_late_panel)"
                 "true, std::getenv(\"LIE_DIAG_QWEN_LATE_GDN_PANEL16\")"
                 "late_panel_enabled && !speculative"
                 "start_pos >= 8192 && start_pos % 2048 == 0"
                 "q2_late_panel = late_panel_position && start_pos < q2_panel_limit"
                 "#if LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT\n    constexpr std::uint32_t q2_panel_limit = 32768;\n    constexpr std::uint32_t q4_panel_limit = 262144;\n#else\n    constexpr std::uint32_t q2_panel_limit = 262144;\n    constexpr std::uint32_t q4_panel_limit = 262144;"
                 "q4_late_panel = late_panel_position && start_pos < q4_panel_limit &&\n        (!session.mtp_enabled_ || share_late_q4)"
                 "q4_fixed_prefill_position || q4_late_panel"
                 "MtpTracePosition() == UINT32_MAX && (q4_panel || q2_panel)"
                 "true, std::getenv(\"LIE_DIAG_QWEN_Q4_LATE_RESIDUAL\")"
                 "late_residual_enabled && (!session.mtp_enabled_ || share_late_q4)"
                 "start_pos < 262144 && start_pos % 2048 == 0"
                 "(q4_fixed_prefill_position || late_residual) && n == 2048 && next_norm"
                 "SSM output F16 GEMM failed" "W8A8 GEMM failed"
                 "return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg)")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Selected GDN host/numerical source lost ${fragment}")
  endif()
endforeach()
string(FIND "${code}" "static const bool q2_panel_enabled" panel_begin)
string(FIND "${code}" "MtpTracePosition() == UINT32_MAX && (q4_panel || q2_panel);" panel_end)
if(panel_begin LESS 0 OR panel_end LESS panel_begin)
  message(FATAL_ERROR "Panel16 selection block is missing or out of order")
endif()
math(EXPR panel_length "${panel_end} - ${panel_begin}")
string(SUBSTRING "${code}" ${panel_begin} ${panel_length} panel_code)
set(q2_probe "const bool q2_panel = q2_panel_enabled && (!session.mtp_enabled_ || q2_mtp_panel || c8_panel) &&")
set(q4_probe "const bool q4_late_panel = late_panel_position && start_pos < q4_panel_limit &&")
string(FIND "${panel_code}" "${q2_probe}" q2_begin)
string(FIND "${panel_code}" "${q4_probe}" q4_begin)
if(q2_begin LESS 0 OR q4_begin LESS_EQUAL q2_begin)
  message(FATAL_ERROR "Panel16 Q2 and Q4 selections are missing or out of order")
endif()
math(EXPR q2_length "${q4_begin} - ${q2_begin}")
string(SUBSTRING "${panel_code}" ${q2_begin} ${q2_length} q2_code)
string(SUBSTRING "${panel_code}" ${q4_begin} -1 q4_code)
foreach(model q2 q4)
  foreach(guard "!session.mtp_enabled_" "!correction_hidden && first_layer == 0 && end_layer == c.num_layers"
                "lie_gufo::activation_observer == nullptr")
    string(FIND "${${model}_code}" "${guard}" at)
    if(at LESS 0)
      message(FATAL_ERROR "Panel16 ${model} lost the scoped guard ${guard}")
    endif()
  endforeach()
endforeach()
foreach(guard "l.ffn_gate_exps.type == GgmlType::kIQ2_XXS"
              "l.ffn_up_exps.type == GgmlType::kIQ2_XXS"
              "l.ffn_down_exps.type == GgmlType::kQ2_K")
  string(FIND "${q2_code}" "${guard}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Panel16 Q2 lost the format guard ${guard}")
  endif()
endforeach()
foreach(guard "l.ffn_gate_exps.type == GgmlType::kQ4_K"
              "l.ffn_up_exps.type == GgmlType::kQ4_K"
              "l.ffn_down_exps.type == GgmlType::kMXFP4"
              "panel_gdn = enable_panel_gdn && l.linear && n == 2048 && optimized_prompt"
              "session.VisionLayout().PrefixLength() == 0 && !session.LieSteeringActive()")
  string(FIND "${q4_code}" "${guard}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Panel16 Q4 or shared request lost the guard ${guard}")
  endif()
endforeach()
# Guarded batches defer the projection until all session rows are bound.
# Verify both recurrent launches and the grouped and ordinary consumers in order.
set(previous -1)
foreach(fragment "else if (!LinearAttention(l, session.linear_[il], s_.mixed,\n                                      s_.block_out, n, item.speculative, error,\n                                      true, false))"
                 "if (l.linear && batch_gdn && gdn_active != 0)"
                 "if (!(deferred_pair\n              ? lie_hip_qwen_gdn_pair_batch(group, items.size(), gdn_active, &params, stream_)"
                 ": lie_hip_qwen_gdn_batch(group, items.size(), max_tokens, gdn_active, &params, stream_)"
                 "const auto& projection = l.linear ? l.ssm_out : l.attn_out"
                 "const float* values = l.linear ? base.gdn_out : base.ctx"
                 "grouped_output && lie_qwen_vector_target_output_plan_make(&request, &output_plan)"
                 "lie_hip_qwen_q8_target_output(projection.data, base.x_q8t, base.block_out,"
                 "else if (!DenseBatch(projection, values, base.block_out, rows, error))")
  string(FIND "${batch_code}" "${fragment}" at)
  if(at LESS_EQUAL previous)
    message(FATAL_ERROR "Batched GDN numerical/deferred-output path lost ${fragment}")
  endif()
  set(previous ${at})
endforeach()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_qwen_numerical_identity(ON legacy_identity)
if(legacy_identity MATCHES "/q2-native-gdn-")
  message(FATAL_ERROR "Format-only source acquired native Q2 GDN checkpoint identity")
endif()
lie_variant_files(ON ON format_only changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON batch_code GET "${changed}" "${batch}")
if(code MATCHES "lie_qwen_gdn_host_route_make" OR
   code MATCHES "q4_late_panel|late_residual_enabled|lie_c1_q2_mtp_gdn_panel16|lie_c1_q2_native_gdn|lie_c8_q2_mtp_" OR
   batch_code MATCHES "lie_qwen_gdn_host_route_make")
  message(FATAL_ERROR "Format-only source acquired selected GDN host route")
endif()
foreach(fragment "n_tokens >= 1024" "const bool tiled = MatrixRows(n_tokens)"
                 "const bool half_output =" "if (!project_output)"
                 "if (tiled)" "GatedDeltaNet(" "DenseF16Gemm(" "W8A8Gemm(")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Format-only source lost original GDN choice ${fragment}")
  endif()
endforeach()
message(STATUS "Selected GDN host route and format-only isolation PASS; NOT-INFERENCE")
