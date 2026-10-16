#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify C17 scratch ownership, explicit calls and unchanged numeric bodies."""
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def digest(data):
    return hashlib.sha256(data).hexdigest()
def body(source, name):
    match = re.search(r'\b'+re.escape(name)+r'(?:<[^>]+>)?\s*\(',source)
    assert match, name
    cursor=match.end();depth=1
    while depth:
        depth+=(source[cursor]=='(')-(source[cursor]==')');cursor+=1
    first=source.index('{',cursor);last=first+1;depth=1
    while depth:
        depth+=(source[last]=='{')-(source[last]=='}');last+=1
    return source[first:last]
def tokens(source):
    return re.findall(r'\w+|[^\s\w]',re.sub(r'//[^\n]*|/\*.*?\*/','',source,flags=re.S))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    p=json.loads((ROOT/'third_party/gufo/gpu-scratch-port.json').read_text())
    recipe=json.loads((ROOT/'adapters/gufo-state/gpu-scratch-owned-edits.json').read_text())
    ref=ROOT/p['reference_root'];changed={}
    for edit in recipe['edits']:
        original=(ref/edit['path']).read_text()
        assert digest(original.encode())==p['reference_files'][edit['path']]
        assert edit['old']==original and edit['new']!=original
        changed[edit['path']]=edit['new']
    get=lambda name: next(value for key,value in changed.items() if key.endswith('/'+name))
    common=get('common.hpp');cpp=get('qfn_mmq.hip.cpp');old=(ref/'src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.hip.cpp').read_text()
    assert 'get_ctx_for_device' not in cpp and 'static std::unique_ptr' not in cpp
    assert all(name not in common for name in ['ggml_hip_concurrent_event','ggml_tensor_extra_gpu','ggml_hip_stream_context','pools[','hipblas_handles','hipStreamCreate'])
    assert 'lie_gpu_scratch *owner;' in common and 'lie_gpu_scratch_take' in common and 'lie_gpu_scratch_release' in common
    assert 'qfn_stack_pool' not in get('qfn_ggml_stubs.hip.cpp')
    assert cpp.count('lie_gpu_scratch_bind(')==3
    for name in ['qfn_mmq_sanitize_f32_kernel','qfn_mmq_sanitize_f32']:
        assert body(old,name)==body(cpp,name),name
    # All original operand geometry, quantization, routing and launch order
    # stays exact after replacing only the context acquisition and root argument.
    old_context=r'\s*ggml_backend_hip_context\s*\*\s*ctx\s*=\s*get_ctx_for_device\(dev\);\s*if \(!ctx\) \{.*?\n\s*\}'
    new_context=r'\s*lie_error scratch_error\{\};\s*if \(lie_gpu_scratch_bind\(.*?\n\s*\}\s*ggml_backend_hip_context context\(arena_owner\);\s*auto \*ctx = &context;'
    for name in ['qfn_mmq_dense_impl','qfn_mmq_moe_impl','moe_vector_projection']:
        a,n=re.subn(old_context,' OWNED_CONTEXT; ',body(old,name),flags=re.S);assert n==1,name
        b,n=re.subn(new_context,' OWNED_CONTEXT; ',body(cpp,name),flags=re.S);assert n==1,name
        assert tokens(a)==tokens(b),name
    header=get('qfn_mmq.h');executor=get('executor.cpp');exheader=get('executor.hpp')
    batch=get('batch.cpp')
    original_batch=(ref/'src/models/qwen38_flash_next/kernels/rocm/batch.cpp').read_text()
    restored_batch=batch
    for before in ('qfn_mmq_moe_gated_vec','qfn_mmq_moe_vec'):
        after=p['stateful_symbols'][before]
        assert batch.count(after+'(mmq_scratch_, ')==1
        restored_batch=restored_batch.replace(after+'(mmq_scratch_, ',before+'(')
    assert original_batch==restored_batch
    fixture=(ROOT/'tests/reference/qwen_route_mmq_adapter.hpp').read_text()
    typed=[name for name in p['stateful_symbols'].values()
           if name not in ('lie_qwen_mmq_q8_0_dense','lie_qwen_mmq_moe_vec','lie_qwen_mmq_moe_gated_vec')]
    for name in typed:
        assert body(cpp,name)==body(fixture,name),name
    for before,after in p['stateful_symbols'].items():
        assert after+'(lie_gpu_scratch *arena_owner,' in header
        assert after+'(lie_gpu_scratch *arena_owner,' in cpp
        assert not re.search(r'\b'+before+r'\s*\(',cpp)
        if before!='qfn_mmq_q8_0_dense':
            assert after+'(mmq_scratch_,' in executor,after
    source_callers=set()
    for path in (ref/'src/models/qwen38_flash_next').rglob('*'):
        if path.suffix not in ('.cpp','.hpp','.h','.hip') or not path.is_file():continue
        relative=str(path.relative_to(ref))
        original=path.read_text();selected=changed.get(relative,original)
        assert not re.search(r'\bget_ctx_for_device\s*\(',selected),relative
        for before,after in p['stateful_symbols'].items():
            if re.search(r'\b'+before+r'\s*\(',original):
                assert not re.search(r'\b'+before+r'\s*\(',selected),relative
                if path.name not in ('qfn_mmq.h','qfn_mmq.hip.cpp'):source_callers.add(relative)
    assert {Path(name).name for name in source_callers}=={'executor.cpp','batch.cpp'}
    fixed=get('q2_decode_down_rows.hip')
    original_fixed=(ref/'src/models/qwen38_flash_next/kernels/rocm/q2_decode_down_rows.hip').read_text()
    a=body(original_fixed,'Q2DownRows4').replace('auto* ctx=get_ctx_for_device(ggml_hip_get_device());if(!ctx)return -1;','OWNED_CONTEXT;')
    b=body(fixed,'Q2DownRows4')
    b,n=re.subn(r'lie_error scratch_error\{\};.*?auto\* ctx=&context;','OWNED_CONTEXT;',b,flags=re.S);assert n==1
    assert tokens(a)==tokens(b)
    assert 'Q2DecodeDownRows4(lie_gpu_scratch *arena_owner,' in get('kernels.hpp')
    assert 'Q2DecodeDownRows4(mmq_scratch_,' in executor
    assert 'qfn_mmq::Q2DownRows4(arena_owner,' in fixed
    assert '#include "lie/hip_gpu_scratch.h"' in exheader and 'lie_gpu_scratch* mmq_scratch_{nullptr}' in exheader
    assert 'lie_hip_gpu_scratch_open(0, e->stream_' in executor and 'lie_gpu_scratch_close(&mmq_scratch_' in executor
    original_pool=(ROOT/'tests/reference/gpu_scratch_original.inc').read_text().split('struct qfn_stack_pool :',1)[1]
    assert digest(('struct qfn_stack_pool :'+original_pool).rstrip().encode())==p['original_stack_pool_sha256']
    owner=(ROOT/'src/gpu_scratch.c').read_text()
    assert not any(name in owner for name in ['hipMalloc','hipFree','hipStream','std::','gufo::','ggml_'])
    numeric=json.loads((ROOT/'build/refactor-e-provider-r33-20261016/BUILD-RECEIPT.json').read_text())
    retained={}
    for name,expected in numeric['owned_dispatch_files'].items():
        if name.startswith('kernels/hip/') and name not in ['kernels/hip/gpu_scratch.cpp']:
            assert digest((ROOT/name).read_bytes())==expected,name;retained[name]=expected
    # GLM has its own fixed C17 workspaces. Remove only the unused owning C++
    # context declarations from its private numerical compatibility copy.
    spec=importlib.util.spec_from_file_location('glm_support',ROOT/'tools/prepare-glm53-quant-support.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    glm_manifest=json.loads((ROOT/'config/glm53-qwen-quant-port.json').read_text())
    glm_source=ROOT.parent/'glm53-matrix-selection-plan/.deps/glm53-qwen-quant-kernels-v2'
    support_recipe=json.loads((ROOT/'adapters/gufo-state/quantized-support-owned-edits.json').read_text())
    support=json.loads((ROOT/'third_party/gufo/quantized-support-port.json').read_text())
    before=module.prepare(glm_source,glm_manifest,support_recipe,support)
    after=module.prepare(glm_source,glm_manifest,support_recipe,support,recipe)
    assert before['common.hpp']==next(edit['old'].encode() for edit in recipe['edits'] if edit['path'].endswith('/common.hpp'))
    assert after['common.hpp']==common.encode()
    assert after['qfn_mmq_prelude.h']==before['qfn_mmq_prelude.h']+b'\n#include "lie/gpu_scratch.h"\n'
    assert before.keys()==after.keys()
    assert all(before[name]==after[name] for name in before if name not in ('common.hpp','qfn_mmq_prelude.h'))
    assert all(digest((glm_source/name).read_bytes())==expected for name,expected in glm_manifest['files'].items())
    report={'passed':True,'provider_edits':len(changed),'stateful_symbols':len(p['stateful_symbols']),
            'explicit_context_calls':3,'process_global_context_registry':False,
            'typed_wrapper_fixture_bodies_match_selected_source':len(typed),
            'fixed_Q2_down_explicit_owner_and_numerical_body_unchanged':True,
            'all_product_source_callers':sorted(source_callers),'batched_math_and_launch_order_unchanged':True,
            'numeric_host_bodies_and_launch_order_unchanged':True,
            'unchanged_owned_HIP_files':retained,'GPU_execution':False,
            'glm_verified_files':len(after),'glm_changes_only_unused_context_and_global_header':True,
            'numerical_parity_assessed':False,'performance_assessed':False,
            'final_model_root_retired':False}
    with args.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='unchanged_owned_HIP_files'}))
if __name__=='__main__':main()
