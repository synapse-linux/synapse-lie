#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit shared C17 MMQ policy and unchanged Qwen/GLM numerical launch bodies."""
import argparse, hashlib, json, re, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def function(s,name):
    m=re.search(r'(?:template\s*<[^\n]*>\s*)?(?:static\s+)?(?:size_t|void|int|lie_mmq_device) '+re.escape(name)+r'\(',s)
    if not m: raise ValueError(name)
    b=s.index('{',m.start());i=b+1;depth=1
    while depth: depth+=(s[i]=='{')-(s[i]=='}');i+=1
    return s[m.start():i]

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=Path,required=True);a=a.parse_args()
    p=json.loads((ROOT/'third_party/gufo/mmq-policy-port.json').read_text());ref=ROOT/p['reference_directory']
    assert p['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    for name,digest in p['reference_files'].items():assert hashlib.sha256((ref/name).read_bytes()).hexdigest()==digest,name
    original=(ref/'mmq/mmq.hpp').read_text();recipe=json.loads((ROOT/'adapters/gufo-state/mmq-policy-owned-edits.json').read_text());texts={}
    for e in recipe['edits']:
        name=e['path'].split('/rocm/',1)[1]
        if name not in texts:texts[name]=(ref/name).read_text()
        assert texts[name].count(e['old'])==1,(name,e['old'][:80])
        texts[name]=texts[name].replace(e['old'],e['new'])
    selected=texts['mmq/mmq.hpp'];prefix=original[:original.index('struct mmq_args {')]
    assert selected[:selected.index('struct mmq_args {')]==prefix
    assert hashlib.sha256(prefix.encode()).hexdigest()==p['numerical_prefix_sha256']
    oracle=(ROOT/'tests/reference/mmq_policy_original.hpp').read_text()
    for name in ['mmq_get_nbytes_shared','mul_mat_q_case']:
        assert function(original,name) in oracle,name
    assert function(selected,'mul_mat_q_case').replace('void mul_mat_q_case(','void actual_mul_mat_q_case(') in oracle
    assert function(selected,'mmq_policy_device') in oracle
    # Every original numerical kernel invocation retains text, operands and
    # template flags. Only its existing geometry variable values move to C17.
    launch_old=function(original,'launch_mul_mat_q');launch_new=function(selected,'launch_mul_mat_q')
    pattern=r'(mul_mat_q(?:_stream_k_fixup)?<[^\n]+>\s*<<<.*?>>>\s*\(.*?\);)'
    calls_old=re.findall(pattern,launch_old,re.S);calls_new=re.findall(pattern,launch_new,re.S)
    assert calls_old and calls_old==calls_new
    assert launch_old.count('hipGetLastError()')==launch_new.count('hipGetLastError()')==2
    assert launch_new.count('ctx.pool(id)')==launch_old.count('ctx.pool(id)')==1
    assert 'tmp_fixup.alloc(grid.fixup_floats)' in launch_new and 'grid.fixup_bytes' in launch_new
    assert 'HIP_SET_SHARED_MEMORY_LIMIT' in launch_new
    assert 'GGML_ABORT("Invalid MMQ launch geometry")' in launch_new
    g=p['glm_reference'];before=subprocess.check_output(['git','show',g['source_commit']+':'+g['path']],cwd=ROOT)
    assert hashlib.sha256(before).hexdigest()==g['sha256']
    after=(ROOT/g['path']).read_text();before=before.decode()
    hip_pattern=r'hipLaunchKernelGGL\(.*?\);'
    assert re.findall(hip_pattern,before,re.S)==re.findall(hip_pattern,after,re.S)
    assert after.count('shared_mmq(')==3
    glm_manifest=json.loads((ROOT/g['port_manifest']).read_text())
    for name,digest in glm_manifest['files'].items():
        assert hashlib.sha256((Path(g['port_root'])/name).read_bytes()).hexdigest()==digest,name
    owned=(ROOT/'src/quantized_matrix.c').read_text()
    assert 'hip' not in owned.lower() and 'malloc(' not in owned
    assert 'src/quantized_matrix.c' in (ROOT/'cmake/qwen-matrix.cmake').read_text()
    assert 'src/quantized_matrix.c' in (ROOT/'cmake/glm53/CMakeLists.txt').read_text()
    report={'passed':True,'adapter_edits':len(recipe['edits']),
        'qwen_hip_kernel_calls_unchanged':len(calls_old),'glm_hip_kernel_calls_unchanged':len(re.findall(hip_pattern,after,re.S)),
        'qwen_numerical_prefix_unchanged':True,'query_and_temporary_pool_sequence_preserved':True,
        'common_C17_source':'src/quantized_matrix.c','gpu_execution':False,
        'numerical_parity_assessed':False,'performance_assessed':False,'legacy_pool_and_model_retired':False}
    with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report))
if __name__=='__main__':main()
