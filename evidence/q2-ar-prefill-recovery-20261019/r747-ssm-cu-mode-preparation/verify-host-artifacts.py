# SPDX-License-Identifier: MIT
"""Check saved host-test artifacts and frozen-source preservation; no GPU."""
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
x=read(H/'preparation-result.json')
assert x['passed'] and not x['candidate_HIP_compiled'] and not x['candidate_GPU_tested']
assert all(v['actual_exit_code']==0 for v in read(H/'commands.json'))
for name,wanted in x['source_composition']['generated_sha256'].items():
    assert sha(H/'generated'/name)==wanted,name
tests=[]
for mode in ('normal','sanitized'):
    record=read(H/(mode+'-entry-test.stdout'))
    assert record['pre_enqueue_refusals']==456 and record['sticky_failure_checks']==16
    assert record['valid_shape_alignment_arms']==8 and record['kernarg_bytes']==160
    assert not (H/(mode+'-entry-test.stderr')).read_bytes()
    executable=H/('entry-'+mode)
    assert executable.read_bytes().startswith(b'\x7fELF')
    tests.append(dict(mode=mode,executable_sha256=sha(executable),bytes=executable.stat().st_size,actual_result=record))
assert tests[0]['actual_result']==tests[1]['actual_result']
result=subprocess.run(['readelf','--dynamic',str(H/'entry-sanitized')],capture_output=True,text=True)
(H/'sanitizer-dynamic.stdout').write_text(result.stdout)
(H/'sanitizer-dynamic.stderr').write_text(result.stderr)
assert result.returncode==0 and 'libasan' in result.stdout and 'libubsan' in result.stdout
p=read(H.parent/'r746-q8-cu-mode-model256k/window-plan.json')
for name,wanted in p['source_sha256'].items():assert sha(ROOT/name)==wanted,name
for name,path in p['local_inputs'].items():assert sha(ROOT/path)==p['staged_sha256'][name],name
out=dict(passed=True,CPU_only=True,new_GPU_work=False,executed_host_tests=tests,
    actual_ASan_and_UBSan_runtime_links_verified=True,all_generated_sources_exact=True,
    active_R746_frozen_inputs_unchanged=True,normal_default_changed=False,
    candidate_HIP_compiled=False,candidate_GPU_tested=False,performance_claim=False)
(H/'host-artifact-verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,host_test_binaries=2,pre_enqueue_refusals_per_mode=456,
    sticky_errors_per_mode=16,ASan_UBSan_links_verified=True,GPU_used=False)))
