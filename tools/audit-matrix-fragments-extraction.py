#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the single owned HIP matrix-fragment body and its two adapter bindings."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def function(s,n):
    at=s.index(n+'(');a=s.rfind('\n',0,at)+1
    if s[:a].rstrip().endswith('template <int nbytes, int alignment = 0>'):
        a=s.rfind('template <int nbytes, int alignment = 0>',0,a)
    b=s.index('{',at);i=b+1;d=1
    while d:d+=(s[i]=='{')-(s[i]=='}');i+=1
    return s[a:i]

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=Path,required=True);a=a.parse_args()
    p=json.loads((ROOT/'third_party/gufo/matrix-fragments-port.json').read_text());ref=ROOT/p['reference_directory']
    assert p['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    for name,digest in p['reference_files'].items():assert hashlib.sha256((ref/name).read_bytes()).hexdigest()==digest,name
    original=(ref/'mma.hpp').read_text();assert hashlib.sha256(Path(p['glm_mma_reference']).read_bytes()).hexdigest()==p['reference_files']['mma.hpp']
    body=original[original.index('static __device__ __forceinline__ int ggml_hip_movmatrix'):]
    assert hashlib.sha256(body.encode()).hexdigest()==p['original_fragment_body_sha256']
    owned=(ROOT/'kernels/hip/matrix_fragments.hpp').read_text()
    normalized=body.replace('template <ggml_type type>','template <auto type>')
    old='static __device__ __forceinline__ int get_i(const int l) {\n            if constexpr (supported()) {\n                return threadIdx.x % 16;'
    assert normalized.count(old)==1
    normalized=normalized.replace(old,old.replace('const int l','[[maybe_unused]] const int l'))
    assert normalized in owned
    common=(ref/'common.hpp').read_text()
    for name,digest in p['helpers'].items():
        part=function(common,name)
        if name=='no_device_code':part='[[noreturn]]\n'+part
        assert hashlib.sha256(part.encode()).hexdigest()==digest and part in owned,name
    vendor=(ref/'vendors/hip.h').read_text();part=vendor[vendor.index('#if defined(__gfx900__)'):vendor.index('#ifndef __has_builtin')]
    assert hashlib.sha256(part.encode()).hexdigest()==p['architecture_block_sha256']
    architecture=(ROOT/p['architecture_owner']['path']).read_text()
    assert hashlib.sha256(architecture.encode()).hexdigest()==p['architecture_owner']['sha256'] and part in architecture
    assert '#include "architecture.inc"' in owned
    pushes=re.findall(r'#pragma push_macro\("(\w+)"\)',owned)
    pops=re.findall(r'#pragma pop_macro\("(\w+)"\)',owned)
    assert pushes==list(reversed(pops)) and len(pushes)==len(set(pushes))
    assert 'ggml_backend' not in owned and 'ggml_tensor' not in owned and 'gufo::' not in owned
    assert 'ggml_type' not in owned
    assert not any('common.hpp' in line or 'src/models/' in line for line in owned.splitlines() if line.startswith('#include'))
    recipe=json.loads((ROOT/'adapters/gufo-state/matrix-fragments-owned-edits.json').read_text());texts={}
    for e in recipe['edits']:
        n=e['path'].split('/mmq/',1)[1]
        if n not in texts:texts[n]=(ref/n).read_text()
        assert texts[n].count(e['old'])==1;texts[n]=texts[n].replace(e['old'],e['new'])
    alias=(ROOT/'adapters/hip/matrix-fragments-compat.hpp').read_text()
    assert texts['mma.hpp']==alias and 'namespace ggml_hip_mma = ::lie::hip_matrix::ggml_hip_mma;' in alias
    assert '__device__' not in alias
    assert '#include "matrix_fragments.hpp"' in texts['qfn_mmq_prelude.h']
    glm=(ROOT/'src/models/glm53/qwen_mmq.hip.cpp').read_text()
    assert glm.index('#include "matrix_fragments.hpp"')<glm.index('namespace glm53_qwen_mmq')
    cmake=(ROOT/'cmake/glm53/CMakeLists.txt').read_text()
    assert 'matrix-fragments-compat.hpp' in cmake and 'SYSTEM BEFORE PRIVATE "${glm_fragment_overlay}"' in cmake
    report={'passed':True,'fragment_body_bytes':len(body),'exact_helpers':len(p['helpers']),
        'macro_states_restored':len(pushes),'adapter_edits':len(recipe['edits']),
        'qwen_glm_original_fragment_source_identical':True,'upstream_runtime_types':False,
        'declaration_changes':p['declaration_changes'],'gpu_execution':False,
        'numerical_parity_assessed':False,'performance_assessed':False,
        'remaining_mmq_decoders_quantizer_pool_and_model_retired':False}
    with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report))
if __name__=='__main__':main()
