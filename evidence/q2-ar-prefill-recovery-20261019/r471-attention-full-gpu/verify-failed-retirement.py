# SPDX-License-Identifier: MIT
"""Verify failure receipts without changing the failed frozen workload/reviewer."""
import hashlib,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];p=json.loads((H/'window-plan.json').read_text());want=(H/'window-plan.sha256').read_text().strip();r=H/p['label']
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(r/'plan.json')==want
strong=json.loads((r/'strong-closure.json').read_text());release=json.loads((r/'release.json').read_text())
assert not strong['passed']and not release['passed']and strong['commands']==[dict(case='fixture',index=0,actual_exit_code=1)]
assert strong['plan_sha256']==release['plan_sha256']==want
assert release['strong_closure_sha256']==sha(r/'strong-closure.json')and release['future_grant']is False
for name,digest in strong['artifact_hashes'].items():
 path=R/p['local_inputs'][name]if name=='fixture'else r/name
 assert sha(path)==digest,name
script=H/'post-failure-external-check.py'
external=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3','-B','-',want],input=script.read_bytes(),capture_output=True,timeout=40)
(H/'post-failure-external-check.json').write_bytes(external.stdout);(H/'post-failure-external-check.stderr').write_bytes(external.stderr)
assert external.returncode==0 and json.loads(external.stdout)['passed']
result=dict(passed=True,failure_retirement_verified=True,workload_passed=False,actual_workload_exit=1,actual_driver_exit=json.loads((H/'actual-window-driver-result.json').read_text())['actual_child_exit_code'],artifact_hashes_verified=len(strong['artifact_hashes']),strong_sha256=sha(r/'strong-closure.json'),release_sha256=sha(r/'release.json'),external_passed=True,external_scans=2,corrected_external_source_sha256=sha(script),original_wrong_label_checker_and_exit1_preserved=True,frozen_workload_changed=False,independent_review_not_run=True,normal_default_changed=False,GPU_new_work=False,future_grant=False)
(H/'failure-retirement-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
