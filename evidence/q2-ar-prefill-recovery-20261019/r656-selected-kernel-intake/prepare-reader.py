# SPDX-License-Identifier: MIT
"""Reuse the closed, trace-checked parser for the current normal R655 build."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
source=E/'r629-selected-kernel-costs/reprice.py'
raw=source.read_bytes();text=raw.decode()
changes=[
    ("Q=E/'r628-ssm-lds-layout-normal8k';F=E/'r606-selected-sustained-profile'",
     "Q=E/'r655-ssm-grid4-normal8k';F=E/'r606-selected-sustained-profile'"),
    ("def family(name):return rules.family(p['native_ssm_kernel'] if name==p['candidate_ssm_kernel'] else name)",
     "hc=read(E/'r649-hc-up-panel-normal8k/window-plan.json')\n"
     "ssm=read(E/'r628-ssm-lds-layout-normal8k/window-plan.json')\n"
     "normalizations={hc['candidate_hc_kernels'][k]:hc['native_hc_kernels'][k] for k in hc['native_hc_kernels']}\n"
     "normalizations[p['candidate_kernel']]=ssm['native_ssm_kernel']\n"
     "normalizations[p['native_kernel']]=ssm['native_ssm_kernel']\n"
     "def family(name):return rules.family(normalizations.get(name,name))"),
    ("assert len(kernels)==110", "assert len(kernels)==2*len(saved['profiles'][0]['prefill_counts'])"),
    ("selected_build='build/q2-ssm-lds-layout-normal-r627'", "selected_build='build/ssm-grid4-normal-r654'"),
    ("docs/development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json",
     "docs/development/validation/qwen-ssm-grid4-normal8k-r655-2026-10-31.json"),
    ("schema='lie.qwen.selected-kernel-costs.v1'", "schema='lie.qwen.r656-selected-normal-kernel-costs.v1'"),
    ("family_rule_sha256=sha(helper),", "family_rule_sha256=sha(helper),role_normalizations=normalizations,"),
]
for old,new in changes:
    assert text.count(old)==1,(old,text.count(old))
    text=text.replace(old,new,1)
(H/'reprice.py').write_text(text)
(H/'reader-binding.json').write_text(json.dumps(dict(
    source=str(source.relative_to(R)),source_sha256=hashlib.sha256(raw).hexdigest(),
    generated_sha256=hashlib.sha256(text.encode()).hexdigest(),
    changes=[dict(before=a,after=b) for a,b in changes],
    numerical_code_changed=False,new_GPU_requests=0),indent=2)+'\n')
