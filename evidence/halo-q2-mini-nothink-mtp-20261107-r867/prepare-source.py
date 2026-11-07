# SPDX-License-Identifier: MIT
from pathlib import Path
import ast,hashlib,json
R=Path.cwd();H=R/'evidence/halo-q2-mini-nothink-mtp-20261107-r867';O=H.parent/'halo-q2-mini-nothink-mtp-20261107-r848';B=R/'evidence/q2-ar-prefill-recovery-20261019/r866-mini-context-server-build'
read=lambda p:json.loads(Path(p).read_bytes());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'plan-draft.json').exists()
v=read(B/'verification.json');assert v['passed'] and v['external_passed']
bp=read(B/'masked-build-plan.json');bw=B/bp['label']/'workspace';proof=read(bw/'build/build-receipt.json')
assert proof['passed'] and proof['actual_CTests']==2 and proof['all39_numerical_images_byte_identical']
server=bw/proof['binaries']['server']['path'];assert sha(server)==proof['binaries']['server']['sha256']
names=['common.py','external-check.py','q2_process.py','review.py','session.py','trial_result.py','launch-window.py','read-status.py','collect.py','make-summary.py','test-preparation.py']
for name in names:(H/name).write_bytes((O/name).read_bytes())
s=(O/'window-runner.py').read_text();assert s.count('lie-q2-mini-mtp-r848-')==1
s=s.replace('lie-q2-mini-mtp-r848-','lie-q2-mini-mtp-r867-');(H/'window-runner.py').write_text(s)
def funcs(s):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
a,b=funcs((O/'window-runner.py').read_text()),funcs(s);unchanged=[n for n in a if a[n]==b[n]];assert set(a)-set(unchanged)=={'validate'}
p=read(O/'window-plan.json');p['label']=H.name
for j in p['evaluation']['jobs']:j['job_name']=j['job_name'].replace('r848-','r867-')
p['server_sha256']=sha(server)
for name in p['local_inputs']:
 f=server if name=='synapse-lie-server' else H/name;p['local_inputs'][name]=str(f.relative_to(R));p['staged_sha256'][name]=sha(f)
p['runner_source_sha256']=sha(H/'window-runner.py');p.pop('local_validation',None)
p['server_build_proof_sha256']=sha(bw/'build/build-receipt.json')
p['owner_direction']='Fresh explicit owner request: run original Terminal Bench Mini with thinking OFF and embedded MTP ON. One original Core-19 suite, one attempt per task, C1, context256K/Yarn2/chunk2048/output16384, automatic RAM KV and live cache ON. Same selected R790 model and all39 R757 numerical images; only committed HTTP context-error classification fix525639a18 is relinked by R866. No experimental Q8 hints or other numerical optimization is promoted. Original Mini/Harbor/tasks/prompts/verifiers/sampling/timeouts unchanged. GLM off, standing owner waiver of FDs/ports, live guards and CPU100C. Previous R792/R848 evidence retained; no future grant.'
p['scope']='Fresh original Mini Core-19 Qwen Q2, thinking OFF, embedded MTP ON, qualified R790 model and exact39 R757 GPU images with isolated committed HTTP response fix. Original tasks/agent/verifiers and Mini CLI, one attempt/task C1, no retries or harness patches. Automatic RAM KV and live cache. No build/install/tuning/model hash/conversion/foreign cleanup/deployment/future grant during this run. Owned process/group/container retirement, strong closure, release and external verification. Three unscored prefix admission requests are retained unchanged.'
p['predecessor_state']='R866 isolated HTTP server relink passed actual normal/sanitized CTests and independent review, closed/released/external verified. R864 actual Q8 route profiles and R865 local host-only repair remain private; no model hint default is promoted.'
(H/'plan-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
record=dict(passed=True,GPU_used=False,previous_suite_preserved=True,original_session_identical=sha(H/'session.py')==sha(O/'session.py'),unchanged_runner_functions=unchanged,sole_runner_change='Exact owned job prefix r848 to r867',server_sha256=sha(server),server_build_proof_sha256=p['server_build_proof_sha256'],all39_numerical_images_unchanged=True,source_sha256={n:sha(H/n) for n in names})
(H/'preparation.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,server_sha256=sha(server),new_GPU_work=False)))
