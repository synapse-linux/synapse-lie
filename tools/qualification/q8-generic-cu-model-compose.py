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
)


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
        device='gfx1151',storage='original_Q8_0_Q8_1_F32',
        eligible=[dict(M=128,K=2560,route='eager'),dict(M=128,K=2560,route='graph'),
                  dict(M=512,K=2560,route='graph'),dict(M=2560,K=640,route='graph')],
        per_operation_HIP_capture_query=False,normal_provider_recipe_changed=False,
        normal_model_promoted=False,HIP_compilation_verified=False,
        model_launch_verified=False,model_performance_measured=False,future_grant=False)


if __name__=='__main__':
    import sys
    parent,destination=map(Path,sys.argv[1:])
    generated,proof=compose(parent.read_bytes())
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'executor.cpp').write_bytes(generated)
    (destination/'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
