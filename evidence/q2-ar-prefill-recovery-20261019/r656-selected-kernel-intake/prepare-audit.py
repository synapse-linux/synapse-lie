# SPDX-License-Identifier: MIT
"""Rebind the existing complete-function auditor to the current normal archive."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parent;R=H.parents[2]
p=E/'r629-selected-kernel-costs/audit-q2.py';raw=p.read_bytes();s=raw.decode()
edits=[("Q = H.parent / 'r627-ssm-lds-layout-normal-preparation'", "Q = H.parent / 'r654-ssm-grid4-normal-preparation'"),
       ("build['other35_complete_GPU_images_exact']", "build['other36_complete_images_exact']")]
for a,b in edits:
    assert s.count(a)==1,(a,s.count(a))
    s=s.replace(a,b,1)
(H/'audit-q2.py').write_text(s)
(H/'audit-binding.json').write_text(json.dumps(dict(
    source=str(p.relative_to(R)),source_sha256=hashlib.sha256(raw).hexdigest(),
    generated_sha256=hashlib.sha256(s.encode()).hexdigest(),
    edits=[dict(before=a,after=b) for a,b in edits],GPU_used=False),indent=2)+'\n')
