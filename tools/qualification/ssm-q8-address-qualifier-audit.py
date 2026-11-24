# SPDX-License-Identifier: MIT
"""Prove unchanged numerical images, full original oracles and current client linkage."""
import ast
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r577-ssm-q8-address-qualifier'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('q8_fixture_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
build=read(H/'build-result.json')
proof=read(R/'docs/development/validation/qwen-ssm-q8-native-address-preparation-2026-10-29.json')
raw=read(R/'docs/development/validation/qwen-ssm-q8-address-preparation-2026-10-29.json')
images={}
for role,fixture in build['fixtures'].items():
    exe=R/fixture['path'];assert sha(exe)==fixture['sha256']
    wanted=raw['image'] if role=='raw' else proof['images']['candidate']
    expected=R/wanted['path'];assert sha(expected)==wanted['sha256']
    found=extract_codeobjects(exe,H/(role+'-images'))
    match=[p for p in found if sha(p)==wanted['sha256']];assert len(match)==1
    before={m['.name']:m for m in isa.metadata([expected])};after={m['.name']:m for m in isa.metadata(match)}
    assert before==after and len(after)==(2 if role=='raw' else 27)
    for name in before:assert function_extent(expected,name)[1:]==function_extent(match[0],name)[1:]
    images[role]=dict(path=str(match[0].relative_to(R)),sha256=wanted['sha256'],bytes=expected.stat().st_size,
        all_functions_and_full_metadata_exact=len(after))
    compile_file=R/'build/q2-ssm-q8-address-qualifier-r577/compile_commands.json'
    commands=read(compile_file)
    assert all(not p['file'].endswith(('ssm-q8-native-address-probe.hip','ssm-q8-address-compile.hip')) for p in commands)

original=read(H/'original-oracles.raw.json')
functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
key='tools/qualification/review-ssm-wave16.py';before=base64.b64decode(original[key]['data']).decode();now=(R/key).read_text()
a,b=functions(before),functions(now);unchanged=set(a)-{'check','log_check'}
assert all(a[n]==b[n] for n in unchanged)
marker=" witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()]"
assert before[before.index(marker):]==now[now.index(marker):]
key='tools/qualification/review-ssm-register-b.py'
assert functions(base64.b64decode(original[key]['data']).decode())['loaded_check']==functions((R/key).read_text())['loaded_check']
key='tools/qualification/ssm-wave16-gpu.cpp';before=base64.b64decode(original[key]['data']).decode();now=(R/key).read_text()
marker='    auto verify=[&](unsigned n,unsigned mode,bool replay){'
def verify(text):
    start=text.index(marker);return text[start:text.index('\n    };',start)+len('\n    };')]
assert verify(before)==verify(now)
paths=['tools/qualification/ssm-wave16-gpu.cpp','tools/qualification/ssm-q8-byte-transport.cpp',
    'tools/qualification/review-ssm-wave16.py','tools/qualification/review-ssm-register-b.py',
    'tools/qualification/review-ssm-q8-native-address.py','tools/qualification/review-ssm-q8-byte-transport.py',
    'tools/qualification/test-ssm-q8-byte-transport-review.py','tools/qualification/test-ssm-q8-native-address-review.py',
    'tools/qualification/test-ssm-scale-register-graph.c','tools/qualification/ssm-probe-graph.h',
    'tools/qualification/ssm_q8_address_component/CMakeLists.txt','tools/qualification/ssm_q8_address_component/symbols.h.in',
    'tools/qualification/ssm-q8-address-qualifier-build.py','tools/qualification/ssm-q8-address-qualifier-audit.py']
record=dict(passed=True,GPU_used=False,numerical_object_recompiled=False,raw_probe_recompiled=False,
    images=images,fixtures=build['fixtures'],symbols=build['symbols'],
    original_oracle_functions_AST_exact=sorted(unchanged),original_full_array_FP64_suffix_literal=True,
    original_CPP_full_array_FP64_lambda_literal=True,original_loaded_module_checker_AST_exact=True,
    actual_device_numerics_qualified=False,performance_assessed=False,normal_default_changed=False,
    source_sha256={name:sha(R/name) for name in paths},future_grant=False)
(H/'linked-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,images={k:v['all_functions_and_full_metadata_exact'] for k,v in images.items()})),flush=True)
