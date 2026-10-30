# SPDX-License-Identifier: MIT
"""Finish only post-release verification after the retained wrong-path refusal."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
p=json.loads((H/'window-plan.json').read_text());r=H/p['label']
def sha(f):
 with Path(f).open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
strong=json.loads((r/'strong-closure.json').read_text())
for name,want in strong['artifact_hashes'].items():
 file=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else r/name
 assert sha(file)==want,name
original=(H/'external-check.py').read_bytes();corrected=(H/'external-check-r591.py').read_bytes()
assert original.replace(b'lie-iq2-global32-model8k-20261030-r589',p['label'].encode())==corrected
assert sha(H/'external-check.py')==p['external_checker_sha256']
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
 '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3','-B','-',(H/'window-plan.sha256').read_text().strip()],input=corrected,capture_output=True,timeout=40)
(H/'external-check-r591.json').write_bytes(result.stdout);(H/'external-check-r591.stderr').write_bytes(result.stderr)
(H/'external-corrected-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,GPU_used=False))+'\n')
assert result.returncode==0 and json.loads(result.stdout)['passed'],result.stderr
review=json.loads((r/'independent-review.json').read_text());launch=json.loads((H/(p['label']+'-launch.json')).read_text())
out=dict(passed=strong['passed']and review['passed']and launch['actual_exit_code']==0,
 artifact_hashes_verified=len(strong['artifact_hashes']),strong_sha256=sha(r/'strong-closure.json'),
 release_sha256=sha(r/'release.json'),external_passed=True,actual_launch_exit=launch['actual_exit_code'],
 quality_assessed=False,external_checker_sha256=sha(H/'external-check-r591.py'),
 frozen_external_checker_exit_code=1,frozen_external_checker_unchanged=True,
 separate_corrected_external_check_changes_base_path_only=True,
 external_result_file='external-check-r591.json',no_GPU_or_model_command_repeated=True,
 collection_transport=dict(archive_bytes=(H/'collected.tar.zst').stat().st_size,archive_sha256=sha(H/'collected.tar.zst'),
  codec='zstd3-long27-single-thread',archive_retransferred=False,frozen_workload_changed=False,
  original_transport_record=(H/'collection-transport.stderr').read_text()))
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
raise SystemExit(0 if out['passed']else 1)
