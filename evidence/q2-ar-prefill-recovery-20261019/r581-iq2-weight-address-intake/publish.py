# SPDX-License-Identifier: MIT
"""Publish a bounded CPU source/ISA intake while the admitted model runs."""
import base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((H/'result.json').read_text());t=json.loads((H/'audit-thermal/result.json').read_text())
assert d['passed']and d['CPU_only']and not d['GPU_used']and not d['new_build']
assert t['exit_code']==t['child_exit_code']==0 and t['reason']is None
for n,w in d['source_sha256'].items():assert sha(R/n)==w,n
raw=(H/'audit-thermal/command.log').read_bytes()
(H/'audit-log.raw.json').write_text(json.dumps(dict(encoding='base64',sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()),indent=2)+'\n')
record=dict(d,local_CPU_peak_C=max(v for k,v in t['peak_c'].items()if 'hwmon6/'in k),local_CPU_limit_C=98,
    next_kernel_or_model_admission_granted=False,receipt_source_sha256=sha(Path(__file__)))
receipt=R/'docs/development/validation/qwen-iq2-weight-address-intake-2026-10-29.json'
receipt.write_text(json.dumps(record,indent=2)+'\n')
c=H.parent/'CURRENT.json';state=json.loads(c.read_text())
assert state['active_gpu_window']['label']=='lie-ssm-q8-buffer-model256k-20261029-r580'
state.update(latest_completed_block='R581 CPU-only actual-IQ2 address intake; both R580 binary modules exact; no new kernel or GPU scope',
    r581=dict(receipt=str(receipt.relative_to(R)),sha256=sha(receipt),GPU_used=False,new_build=False,kernel_implemented=False),
    current_goal_turn_classification='progress:verified the same live R580 through both profile gates;new actual-IQ2 source/ISA and original-byte envelope intake resolves the next distinct compiler hypothesis without changing active code')
c.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,new_build=False,receipt_sha256=sha(receipt),active_R580_unchanged=True)))
