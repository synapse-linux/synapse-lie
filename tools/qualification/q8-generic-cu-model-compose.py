# SPDX-License-Identifier: MIT
"""Bind qualified generic Q8 envelopes to the selected shared C17 caller.

This composes a private model-screen source. It neither changes the normal
provider recipe/default nor admits a build, GPU run or performance result.
The caller's exact fallback, semantic ordinary-AR flag and selected numerical
paths remain intact. The numerical object must be separately imported and
bound to its recorded native/CU images by the model build method.
"""
import hashlib
import json
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


EDITS = (
    ('#include "lie/hip_qwen_vector.h"',
     '#include "lie/hip_qwen_vector.h"\n#include "lie/qwen_q8_generic_cu.h"'),
    ('    const int vector_status = planar_bound\n',
     '''#if defined(LIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN) && LIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN
    bool generic_cu = false;
    if (!planar_bound && !k_cooperative && !register_blocked && !staged_input &&
        !lookahead && !grouped_rows &&
        lie_hip_qwen_q8_generic_cu_try(w.data, q.data, out, &request,
            ordinary_decode, stream_, &generic_cu) != 0) {
      AssignError(error_msg, "Q8 CU-mode enqueue failed");
      return false;
    }
#else
    constexpr bool generic_cu = false;
#endif
    const int vector_status = planar_bound
'''),
    ('        : qfn_mmq_q8_0_dense_vec_preq(w.data, nullptr, q.data, out,\n',
     '        : generic_cu ? 0 : qfn_mmq_q8_0_dense_vec_preq(w.data, nullptr, q.data, out,\n'),
    ('        planar_bound ? LIE_QWEN_DENSE_Q8_PLANAR :\n',
     '        planar_bound ? LIE_QWEN_DENSE_Q8_PLANAR :\n'
     '        generic_cu ? LIE_QWEN_DENSE_Q8_GENERIC_CU_MODE :\n'),
    # Admission is not execution. These three roles previously omitted the
    # existing ordinary-AR flag and silently took Dense's default false.
    ('!Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg)',
     '!Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg, ordinary_input_decode)'),
    ('!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg)',
     '!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg, ordinary_input_decode)'),
    ('                          bool router_ready, bool shared_ready, bool topk_ready) const {',
     '                          bool router_ready, bool shared_ready, bool topk_ready) const {\n'
     '  return MoePrepare(l, x, n_tokens, error_msg, router_ready, shared_ready, topk_ready, false);\n'
     '}\n\n'
     'bool Executor::MoePrepare(const DeviceLayer& l, const float* x,\n'
     '                          std::uint32_t n_tokens, std::string* error_msg,\n'
     '                          bool router_ready, bool shared_ready, bool topk_ready,\n'
     '                          bool ordinary_decode) const {'),
    ('  return shared_ready || MoeShared(l, x, n_tokens, error_msg);',
     '  return shared_ready || MoeShared(l, x, n_tokens, error_msg, ordinary_decode);'),
    ('bool Executor::MoeShared(const DeviceLayer& l, const float* x,\n'
     '                         std::uint32_t n_tokens, std::string* error_msg) const {',
     'bool Executor::MoeShared(const DeviceLayer& l, const float* x,\n'
     '                         std::uint32_t n_tokens, std::string* error_msg) const {\n'
     '  return MoeShared(l, x, n_tokens, error_msg, false);\n'
     '}\n\n'
     'bool Executor::MoeShared(const DeviceLayer& l, const float* x,\n'
     '                         std::uint32_t n_tokens, std::string* error_msg,\n'
     '                         bool ordinary_decode) const {'),
    ('  } else if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,\n'
     '                    error_msg)) {',
     '  } else if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,\n'
     '                    error_msg, ordinary_decode)) {'),
    ('                   bool last_only, const lie_qwen_iq2_prefill_scope* iq2_scope) const {',
     '                   bool last_only, const lie_qwen_iq2_prefill_scope* iq2_scope) const {\n'
     '  return Moe(l, x, out, n_tokens, error_msg, last_only, iq2_scope, false);\n'
     '}\n\n'
     'bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,\n'
     '                   std::uint32_t n_tokens, std::string* error_msg,\n'
     '                   bool last_only, const lie_qwen_iq2_prefill_scope* iq2_scope,\n'
     '                   bool ordinary_decode) const {'),
    ('  if (!MoePrepare(l, x, n_tokens, error_msg)) return false;',
     '  if (!MoePrepare(l, x, n_tokens, error_msg, false, false, false, ordinary_decode)) return false;'),
    ('      if (!Moe(l, s_.mixed, s_.block_out, n, error_msg, false, &iq2_scope))',
     '      if (!Moe(l, s_.mixed, s_.block_out, n, error_msg, false, &iq2_scope,\n'
     '               ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase))'),
)

HEADER_EDITS = (
    ('           bool last_only = false, const lie_qwen_iq2_prefill_scope* iq2_scope = nullptr) const;',
     '           bool last_only = false, const lie_qwen_iq2_prefill_scope* iq2_scope = nullptr) const;\n'
     '  bool Moe(const DeviceLayer& l, const float* x, float* out,\n'
     '           std::uint32_t n_tokens, std::string* error_msg,\n'
     '           bool last_only, const lie_qwen_iq2_prefill_scope* iq2_scope,\n'
     '           bool ordinary_decode) const;'),
    ('                  bool topk_ready = false) const;',
     '                  bool topk_ready = false) const;\n'
     '  bool MoePrepare(const DeviceLayer& l, const float* x,\n'
     '                  std::uint32_t n_tokens, std::string* error_msg,\n'
     '                  bool router_ready, bool shared_ready, bool topk_ready,\n'
     '                  bool ordinary_decode) const;'),
    ('  bool MoeShared(const DeviceLayer& l, const float* x,\n'
     '                 std::uint32_t n_tokens, std::string* error_msg) const;',
     '  bool MoeShared(const DeviceLayer& l, const float* x,\n'
     '                 std::uint32_t n_tokens, std::string* error_msg) const;\n'
     '  bool MoeShared(const DeviceLayer& l, const float* x,\n'
     '                 std::uint32_t n_tokens, std::string* error_msg,\n'
     '                 bool ordinary_decode) const;'),
)


def compose_header(raw):
    original = raw.decode('utf-8')
    source = original
    for before, after in HEADER_EDITS:
        if source.count(before) != 1 or after in source:
            raise ValueError('Generic Q8 semantic header anchor is missing or ambiguous')
        source = source.replace(before, after)
    inverse = source
    for before, after in reversed(HEADER_EDITS):
        if inverse.count(after) != 1:
            raise ValueError('Generic Q8 semantic header inverse is ambiguous')
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Generic Q8 semantic header inverse differs')
    generated = source.encode()
    return generated, dict(schema='lie.q8-generic-cu-model-header-composition.v1',
        passed=True, parent_header_sha256=sha(raw), generated_header_sha256=sha(generated),
        inverse_exact=True, edits=len(HEADER_EDITS), default_ordinary_decode=False,
        legacy_helper_declarations_preserved=True, legacy_helper_wrappers_default_false=True,
        public_model_ABI_changed=False, numerical_code_changed=False,
        model_launch_verified=False, future_grant=False)


def compose(raw):
    original=raw.decode('utf-8')
    if 'LIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN' in original:
        raise ValueError('Generic Q8 model source was already composed')
    source=original
    for before,after in EDITS:
        if source.count(before)!=1 or after in source:
            raise ValueError('Generic Q8 caller anchor is missing or ambiguous')
        source=source.replace(before,after)
    reversed_source=source
    for before,after in reversed(EDITS):
        if reversed_source.count(after)!=1:
            raise ValueError('Generic Q8 caller inverse is ambiguous')
        reversed_source=reversed_source.replace(after,before)
    if reversed_source!=original:
        raise ValueError('Generic Q8 caller inverse differs')
    generated=source.encode()
    return generated,dict(schema='lie.q8-generic-cu-model-composition.v1',
        passed=True,parent_executor_sha256=sha(raw),generated_executor_sha256=sha(generated),
        inverse_exact=True,native_fallback_call_unchanged=True,edits=len(EDITS),
        existing_specialized_routes_take_precedence=True,
        ordinary_AR_semantics_forwarded_to=['indexer.k', 'indexer.q', 'shared.down'],
        private_executor_header_composition_required=True,
        MTP_and_prefill_default_false_preserved=True,
        legacy_helper_signatures_preserved=True, numerical_bodies_duplicated=False,
        device='gfx1151',storage='original_Q8_0_Q8_1_F32',
        eligible=[dict(M=128,K=2560,route='eager'),dict(M=128,K=2560,route='graph'),
                  dict(M=512,K=2560,route='graph'),dict(M=2560,K=640,route='graph')],
        per_operation_HIP_capture_query=False,normal_provider_recipe_changed=False,
        normal_model_promoted=False,HIP_compilation_verified=False,
        model_launch_verified=False,model_performance_measured=False,future_grant=False)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('header',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    parent,header,destination=args.parent,args.header,args.destination
    generated,proof=compose(parent.read_bytes())
    generated_header,header_proof=compose_header(header.read_bytes())
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'executor.cpp').write_bytes(generated)
    (destination/'executor.hpp').write_bytes(generated_header)
    (destination/'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    (destination/'header-composition.json').write_text(json.dumps(header_proof,indent=2)+'\n')
