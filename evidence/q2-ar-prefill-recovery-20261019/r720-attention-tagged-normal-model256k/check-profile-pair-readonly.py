# SPDX-License-Identifier: MIT
"""Read-only early consistency check on the two completed diagnostic cases."""
import base64,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;p=json.loads((H/'window-plan.json').read_bytes())
code='''from pathlib import Path
import hashlib,importlib.util,json
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
plan=json.loads((root/'plan.json').read_bytes())
source=root/'profile-review.py';assert hashlib.sha256(source.read_bytes()).hexdigest()==plan['staged_sha256']['profile-review.py']
progress=[json.loads(x)for x in(root/'keeper-progress.jsonl').read_text().splitlines()]
assert {0,1}<={x['index']for x in progress if x['event']=='case_complete'and x['actual_exit_code']==0}
a=root/'0-profile-control-262144-case-review.json';b=root/'1-profile-candidate-262144-case-review.json'
spec=importlib.util.spec_from_file_location('frozen_profile_consistency',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
proof=module.compare_profiles(json.loads(a.read_bytes()),json.loads(b.read_bytes()))
print(json.dumps(dict(passed=True,CPU_only=True,new_GPU_work=False,active_throughput_samples_read=False,
 control_review_sha256=hashlib.sha256(a.read_bytes()).hexdigest(),candidate_review_sha256=hashlib.sha256(b.read_bytes()).hexdigest(),
 normalized_prefill_counts_equal=True,unrelated_kernel_geometry_equal=True,ordinary_decode_counts_equal=True,signed_diagnostic_ledger_closure_ns=proof['closure_residual_ns'],hardware_cause_claimed=False)))
'''.replace('LABEL',repr(p['label']))
bootstrap='import base64;exec(compile(base64.b64decode("'+base64.b64encode(code.encode()).decode()+'"),"readonly-completed-profile-check","exec"))'
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',"python3 -B -c '"+bootstrap+"'"],capture_output=True,text=True,timeout=25)
(H/'early-profile-pair-check-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stderr=r.stderr),indent=2)+'\n');(H/'early-profile-pair-check.json').write_text(r.stdout)
print(r.stdout,r.stderr);raise SystemExit(r.returncode)
