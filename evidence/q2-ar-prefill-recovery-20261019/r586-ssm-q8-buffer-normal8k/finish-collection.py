# SPDX-License-Identifier: MIT
"""Verify already collected bytes; correct only the external checker's scope path."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

p=read(H/'window-plan.json');want=sha(H/'window-plan.json');run=H/p['label']
assert want==(H/'window-plan.sha256').read_text().strip()
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'collection-thermal/result.json')['child_exit_code']==1
assert 'r585/strong-closure.json' in (H/'external-check.stderr').read_text()
assert (H/'external-check.json').read_bytes()==b''
assert sha(H/'external-check.py')==p['external_checker_sha256']
source=(H/'external-check.py').read_text()
old=p['prior_unstarted_method']['label'];new=p['label']
assert source.count(old)==1 and new not in source
corrected=source.replace(old,new)
assert ast.dump(ast.parse(corrected.replace(new,old)))==ast.dump(ast.parse(source))
checker=H/'external-check-r586.py'
with checker.open('x')as f:f.write(corrected)
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3','-B','-',want]
external=subprocess.run(ssh,input=checker.read_bytes(),capture_output=True,timeout=45)
with(H/'external-check-r586.json').open('xb')as f:f.write(external.stdout)
with(H/'external-check-r586.stderr').open('xb')as f:f.write(external.stderr)
assert external.returncode==0 and json.loads(external.stdout)['passed'],external.stderr
strong,release,review=[read(run/n)for n in ['strong-closure.json','release.json','independent-review.json']]
assert strong['passed']and release['passed']and review['passed']
for name,digest in strong['artifact_hashes'].items():
    file=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else run/name
    assert sha(file)==digest,name
assert strong['plan_sha256']==release['plan_sha256']==review['plan_sha256']==want
assert release['strong_closure_sha256']==sha(run/'strong-closure.json')
assert json.loads(external.stdout)['release_sha256']==sha(run/'release.json')
launch=read(H/(p['label']+'-launch.json'));assert launch['actual_exit_code']==0
transport=json.loads((H/'collection-transport.stderr').read_text())
assert transport['actual_child_exit_code']==0 and transport['error']is None
correction=dict(passed=True,initial_collection_exit_code=1,reason='External checker retained withdrawnR585path; actualR586workload/review0 and archive transfer0.',
    frozen_checker_changed=False,frozen_checker_sha256=p['external_checker_sha256'],
    new_readonly_checker_sha256=sha(checker),only_base_scope_label_changed=True,
    actual_new_checker_exit_code=external.returncode,new_GPU_work=False,
    original_error_retained=True,benchmark_and_frozen_review_unchanged=True)
put(H/'postcollection-path-correction.json',correction)
out=dict(passed=True,artifact_hashes_verified=len(strong['artifact_hashes']),
    strong_sha256=sha(run/'strong-closure.json'),release_sha256=sha(run/'release.json'),
    external_passed=True,external_record='external-check-r586.json',actual_launch_exit=0,
    quality_assessed=False,external_checker_sha256=sha(checker),
    frozen_external_checker_sha256=p['external_checker_sha256'],
    postcollection_correction_sha256=sha(H/'postcollection-path-correction.json'),
    collection_transport=dict(codec='zstd3-long27-single-thread',archive_bytes=(H/'collected.tar.zst').stat().st_size,
        archive_sha256=sha(H/'collected.tar.zst'),frozen_workload_changed=False,transport_record=transport))
put(H/'verification.json',out)
print(json.dumps(out))
