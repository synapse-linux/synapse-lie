# SPDX-License-Identifier: MIT
"""Reuse the complete Q8 qualifier with selected-CU control and weight hints.

Only entry identities, dispatch and build-info change. Original operands,
full-array checks, FP64 oracle, graph lifetimes and balanced timing stay exact.
"""
import hashlib
import json
from pathlib import Path

CONTROL_SYMBOL='_ZN3lie8qwen_hip6vectorL24mul_mat_vec_q8_k_cu_modeEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf'
ORIGINAL_SYMBOL='_ZN3lie8qwen_hip6vectorL28mul_mat_vec_q8_k_cooperativeEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf'
CANDIDATE_SYMBOL=CONTROL_SYMBOL.replace('L24mul_mat_vec_q8_k_cu_mode',
    'L28mul_mat_vec_q8_k_weight_hint')
GUARD='''#if !defined(LIE_Q8_CU_MODE_QUALIFICATION) || LIE_Q8_CU_MODE_QUALIFICATION != 1
#error "The weight-hint client requires the common one-row CU qualifier path"
#endif
#if defined(LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION) || defined(LIE_Q8_PAIRED_TRANSPORT_QUALIFICATION) || defined(LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION) || defined(LIE_Q8_LOCAL_OWNER_QUALIFICATION) || defined(LIE_Q8_COMPACT_SCALES_QUALIFICATION) || defined(LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION)
#error "The weight-hint client is one selected-CU versus weight-hint axis"
#endif
'''
EDITS=(
    ('#include "lie/hip_qwen_vector.h"',GUARD+'#include "lie/hip_qwen_vector.h"'),
    ('#include "q8-k-row-pairs-probe.h"',
     '#include "q8-k-row-pairs-probe.h"\n#include "q8-weight-cache-hint-probe.h"'),
    (' "'+ORIGINAL_SYMBOL+'",',' "'+CONTROL_SYMBOL+'",'),
    (' return lie_qualify_q8_cu_mode(io,r,stream);',
     ' return lie_qualify_q8_weight_cache_hint(io,r,stream);'),
    ('lie_hip_qwen_q8_vector_k_cooperative(v.io.weights,v.io.input,v.io.output,&v.request,own.stream)',
     'lie_qualify_q8_cu_mode(&v.io,&v.request,own.stream)'),
    (r'\"operator\":\"q8-cu-mode\"',r'\"operator\":\"q8-weight-cache-hint\"'),
    (r'\"candidate_CU_mode\":true}',
     r'\"candidate_CU_mode\":true,\"native_CU_mode\":true,\"only_weight_code_scale_hints\":true}'),
)


def compose(raw):
    text=raw.decode()
    for before,after in EDITS:
        if text.count(before)!=1 or after in text:
            raise ValueError('Original Q8 client identity/dispatch changed or ambiguous')
        text=text.replace(before,after,1)
    inverse=text
    for before,after in reversed(EDITS):
        if inverse.count(after)!=1:raise ValueError('Ambiguous qualifier inverse')
        inverse=inverse.replace(after,before,1)
    if inverse.encode()!=raw:raise ValueError('Original complete qualifier did not restore exactly')
    result=text.encode()
    return result,dict(passed=True,source_sha256=hashlib.sha256(raw).hexdigest(),
        candidate_sha256=hashlib.sha256(result).hexdigest(),edits=len(EDITS),inverse_exact=True,
        native_control_symbol=CONTROL_SYMBOL,control_entry='lie_qualify_q8_cu_mode',
        expected_candidate_symbol=CANDIDATE_SYMBOL,
        candidate_entry='lie_qualify_q8_weight_cache_hint',
        native_control_is_selected_CU=True,old_WGP_control_selected=False,
        original_arrays_oracle_graph_timing_source_unchanged=True,
        actual_GPU_client_compiled=False,GPU_work=False,performance_measured=False)


if __name__=='__main__':
    import sys
    source,destination=map(Path,sys.argv[1:])
    destination.parent.mkdir(parents=True,exist_ok=True)
    code,proof=compose(source.read_bytes())
    destination.write_bytes(code)
    destination.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
