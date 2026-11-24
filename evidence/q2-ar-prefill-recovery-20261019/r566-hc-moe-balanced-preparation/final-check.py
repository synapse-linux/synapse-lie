# SPDX-License-Identifier: MIT
"""Check the complete local receipt and charge the narrower tail requests."""
import hashlib
import json
from pathlib import Path
import re
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda d:json.dumps(d,indent=2)+'\n'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
dest=R/'docs/development/validation/qwen-hc-moe-balanced-preparation-2026-10-29.json'
r=read(dest);q=read(H/'qualifier-result.json');isa=read(H/'ISA-proof.json')
assert r['passed']and q['passed']and isa['passed']and not r['GPU_used']
for name,digest in r['source_sha256'].items():assert sha(R/name)==digest,name
assert sha(R/r['fixture']['path'])==r['fixture']['sha256']
assert sha(R/r['object']['path'])==r['object']['sha256']
assert sha(R/r['archive']['path'])==r['archive']['sha256']
assert r['resources']['parent']['VGPR']==r['resources']['candidate']['VGPR']==91
assert r['resources']['parent']['LDS']==r['resources']['candidate']['LDS']==20992
host=re.findall(r'^\d+/\d+ Test #\d+: ([\w-]+) \.+ +Passed ',(H/'CTest.log').read_text(),re.M)
readers=re.findall(r'^\d+/\d+ Test #\d+: ([\w-]+) \.+ +Passed ',(H/'reader-CTest.log').read_text(),re.M)
assert len(host)==8 and set(host)=={f'hc-moe-balanced-{kind}-{mode}'for kind in ('map','binding','entry','graph')for mode in ('normal','sanitized')}
assert len(readers)==4 and set(readers)=={'hc-moe-'+name+'-review'for name in ('balanced','wave-scale','register-even','next')}
assert all(c['actual_exit_code']==0 for c in read(H/'commands.json')+read(H/'fixture-commands.json'))
thermal=[read(H/n/'result.json')for n in ('build-thermal','fixture-thermal','intake-thermal','publication-thermal')]
assert all(t['exit_code']==t['child_exit_code']==0 and t['reason']is None for t in thermal)
peak=max(v for t in thermal for v in t['peak_c'].values());assert peak<98
requests=dict(scope='Logical typed source requests per HC token row,one expert;not issued instructions or physical transactions.',
    native_expert_loads=dict(vector16=320,vector4=0,bytes=5120),
    balanced_expert_loads=dict(vector16=256,vector4=256,bytes=5120),
    native_shared_F32_loads=dict(vector16=640,vector8=0,bytes=10240),
    balanced_shared_F32_loads=dict(vector16=512,vector8=256,bytes=10240),
    native_shared_MoE_stores=dict(vector16=640,vector8=0,bytes=10240),
    balanced_shared_MoE_stores=dict(vector16=512,vector8=256,bytes=10240),
    extra_narrow_requests_charged=True,expected_speedup=None)
for key,value in requests.items():
    if isinstance(value,dict):assert sum(int(k.removeprefix('vector'))*v for k,v in value.items()if k.startswith('vector'))==value['bytes']
r['logical_typed_request_budget']=requests
r['CPU_build_test_peak_c']=r['CPU_peak_c'];r['CPU_peak_c']=peak
r['final_local_check_source_sha256']=sha(Path(__file__))
dest.write_text(body(r))
state=read(H.parent/'CURRENT.json');state['r566']['sha256']=sha(dest)
(H.parent/'CURRENT.json').write_text(body(state))
record=dict(passed=True,GPU_used=False,source_artifact_and_original_CTest_exits_verified=True,
    local_source_and_binary_hashes_verified=True,CPU_peak_c=peak,CPU_limit_c=98,
    logical_typed_request_budget=requests,validation_record_sha256=sha(dest),
    GPU_numerics_and_performance_pending=True,normal_default_changed=False,future_grant=False)
(H/'final-checks.json').write_text(body(record))
print(json.dumps(dict(passed=True,GPU_used=False,CPU_peak_c=peak,extra_narrow_requests_charged=True)),flush=True)
