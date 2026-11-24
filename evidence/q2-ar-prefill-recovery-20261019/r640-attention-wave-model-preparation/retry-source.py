# SPDX-License-Identifier: MIT
"""Rerun only the whitespace-classification failure; preserve initial CTest."""
import hashlib,json,os,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/attention-wave-model-contract-r640'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
first=ET.parse(H/'integration-junit.xml').getroot()
prior=[]
for case in first.findall('testcase'):
    if case.get('name')=='attention_wave_source_recipe':
        assert case.find('failure') is not None
    else:
        assert case.find('failure') is None
        prior.append(dict(name=case.get('name'),seconds=float(case.get('time')),
                          output=case.findtext('system-out')))
assert len(prior)==4
commands=[]
def run(label,args):
    with (H/(label+'.log')).open('xb')as log:
        code=subprocess.run(list(map(str,args)),cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=list(map(str,args)),actual_exit_code=code))
    (H/'source-retry-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,code,flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-2400:]);raise SystemExit(code)
run('source-retry-configure',['cmake','-S',R/'tools/qualification/attention_wave_model','-B',B])
run('source-retry-ctest',['ctest','--test-dir',B,'--parallel','1','-R','^attention_wave_source_recipe$',
    '--output-on-failure','--output-junit',H/'source-retry-junit.xml'])
root=ET.parse(H/'source-retry-junit.xml').getroot()
assert root.get('failures')=='0' and len(root.findall('testcase'))==1
c=root.find('testcase');assert c.get('status')=='run'
prior.append(dict(name=c.get('name'),seconds=float(c.get('time')),output=c.findtext('system-out')))
old=json.loads((R/'adapters/gufo-state/qwen-q2-code-address-model-entry-edits.json').read_text())
s=(H.parent/'r632-q2-code-global32-model-preparation/model-executor.cpp').read_text()
for e in reversed(old['edits']):
    assert s.count(e['new'])==1;s=s.replace(e['new'],e['old'])
assert (B/'executor.cpp.native').read_text()==s
assert hashlib.sha256(s.encode()).hexdigest()=='c14002eef37472c8581ad8f295dee99cdaa3831c0151e03d4b32ce7d5547a201'
sources=[
 'include/lie/qwen_attention_view.h','include/lie/qwen_attention_wave_model.h',
 'include/lie/hip_qwen_attention_wave_model.h','src/models/qwen_attention_view.c',
 'src/models/qwen_attention_wave_model.c','src/models/qwen_attention_wave_submit.c',
 'tools/qualification/test-attention-wave-model.c','tools/qualification/test-attention-query-group.c',
 'tools/qualification/attention-query-group.h','tools/qualification/attention-query-group-plan.c',
 'tools/qualification/attention_wave_model/CMakeLists.txt','tests/qwen_attention_wave_model_recipe.cmake',
 'adapters/gufo-state/qwen-attention-wave-model-entry-edits.json','cmake/qwen-attention-wave-model.cmake',
 'cmake/provider/Source.cmake','cmake/provider/Build.cmake','cmake/gufo-runtime/CMakeLists.txt',
 'cmake/qwen-matrix.cmake','CMakeLists.txt']
result=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
 tests=prior,initial_ctest_exit=8,initial_failure='Expected CMake error was wrapped across a newline; whitespace classifier corrected only',
 numerical_source_rebuilt=False,runtime_contract_tests_repeated=False,
 canonical_native_executor_sha256=hashlib.sha256(s.encode()).hexdigest(),
 canonical_private_executor_sha256=hashlib.sha256((B/'executor.cpp').read_bytes()).hexdigest(),
 source_sha256={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in sources})
(H/'integration-tests.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,tests=len(prior),GPU_used=False,performance_assessed=False)),flush=True)
