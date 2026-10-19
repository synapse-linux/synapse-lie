#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check recurrent numerical/source and typed-launch ownership, without GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]

def function(text,name,prefix=r'(?:void|bool) '):
    m=re.search(prefix+re.escape(name)+r'\(',text)
    if not m:raise ValueError('Missing reference function: '+name)
    b=text.index('{',m.start());depth=1;i=b+1
    while depth:depth+=(text[i]=='{')-(text[i]=='}');i+=1
    return text[m.start():i]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    p=json.loads((ROOT/'third_party/gufo/qwen-recurrent-port.json').read_text())
    assert p['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    ref=ROOT/p['reference_directory']
    for name,sha in p['reference_files'].items():assert hashlib.sha256((ref/name).read_bytes()).hexdigest()==sha,name
    admission=ROOT/p['admission_reference']['path']
    assert hashlib.sha256(admission.read_bytes()).hexdigest()==p['admission_reference']['sha256']
    config=admission.read_text()
    assert 'c.ssm_conv_kernel != 4' in config and 'c.ssm_head_dim != 128' in config and 'c.ple_conv_kernel != 4' in config
    old=(ref/'kernels.hip.cpp').read_text()
    parts={'recurrent':old[old.index('__global__ void PleGateKernel'):old.index('// prepare numerical bodies are owned')],
           'copy':function(old,'CopyKernel',r'__global__ void '),
           'softplus':old[old.index('__device__ __forceinline__ float SoftplusF'):old.index('using lie::qwen_hip::scalar::SiluF')]}
    target=(ROOT/'kernels/hip/qwen_flash/recurrent.hpp').read_text()
    for name,part in parts.items():
        assert hashlib.sha256(part.encode()).hexdigest()==p['exact_sections'][name],name
        assert part in target,name
    names=['PleGate','PleConv','PleInject','RestoreGdnState','GatedDeltaNet','GatedDeltaNetBatch']
    reference=(ROOT/'tests/reference/qwen_recurrent_launch.hpp').read_text()
    for name in names:
        body=function(old,name)
        if name=='RestoreGdnState':
            body=body.replace('RestoreGdnStateKernel<<<(count + 255) / 256, 256, 0, stream>>>(',
                '((void)stream,record("RestoreGdnStateKernel",dim3((count+255)/256),dim3(256),').replace(
                'state, snapshots, keep, k_heads, v_heads);','state, snapshots, keep, k_heads, v_heads));')
        assert body in reference,name
    recipe=json.loads((ROOT/'adapters/gufo-state/recurrent-owned-edits.json').read_text())
    texts={name:(ref/name).read_text() for name in ['kernels.hip.cpp','kernels.hpp']}
    for e in recipe['edits']:
        name=e['path'].rsplit('/',1)[1]
        assert texts[name].count(e['old'])==1,(name,e['old'][:80])
        texts[name]=texts[name].replace(e['old'],e['new'])
    assert 'using RollbackRows=lie_qwen_rollback_rows;' in texts['kernels.hpp']
    assert 'using GdnBatchItem=lie_qwen_gdn_batch_item;' in texts['kernels.hpp']
    for name in ['recurrent.hip','recurrent.hpp']:
        candidate=(ROOT/'kernels/hip/qwen_flash'/name).read_text()
        assert 'gufo::' not in candidate
        assert 'src/models/' not in '\n'.join(line for line in candidate.splitlines() if line.startswith('#include'))
    out=dict(passed=True,numerical_sections=3,original_launchers=6,
        exact_replacements=len(recipe['edits']),typed_batch_and_rollback=True,
        kernel1_policy='Explicit refusal: original launcher creates zero-size history grids; no supported current model uses it.',
        gpu_run=False,numerical_parity_assessed=False,performance_assessed=False)
    with args.output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))

if __name__=='__main__':main()
