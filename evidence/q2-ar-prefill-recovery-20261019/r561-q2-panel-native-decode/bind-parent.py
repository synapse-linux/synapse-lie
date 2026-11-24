# SPDX-License-Identifier: MIT
"""Prove the scalar control's full parent image is in the retained measured client."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import codeobject_spans
proof=read(H/'ISA-proof.json')
assert proof['passed'] and proof['selected_parent_scalar_body_exact']
parent=proof['entries']['selected_parent']
image=R/parent['image_path']
assert sha(image)==parent['image_sha256']
archive_record=R/'evidence/q2-ar-prefill-recovery-20261019/r558-q2-panel-short-policy/qualified-clients-archive.json'
archive=read(archive_record)
client=next(c for c in archive['clients'] if c['role']=='captured')
binary=R/'build/q2-panel-short-policy-r558'/client['archive_member']
assert sha(binary)==client['sha256'] and binary.stat().st_size==client['bytes']
with tempfile.TemporaryDirectory(prefix='q2-parent-image-',dir=R/'build/q2-panel-native-decode-r561-hip2') as tmp:
    out=Path(tmp)/'fatbin.bin'
    subprocess.run(['objcopy','-O','binary','--only-section=.hip_fatbin',str(binary),str(out)],check=True)
    raw=out.read_bytes()
    spans=codeobject_spans(raw)
    expected=image.read_bytes()
    matches=[i for i,(at,n) in enumerate(spans) if raw[at:at+n]==expected]
    assert len(matches)==1
record=dict(passed=True,GPU_used=False,model_inference=False,
    selected_client=dict(path=str(binary.relative_to(R)),sha256=client['sha256'],bytes=client['bytes']),
    measured_client_archive_record_sha256=sha(archive_record),
    complete_parent_image_sha256=parent['image_sha256'],
    embedded_image_index=matches[0],embedded_image_count=len(spans),
    selected_parent_function_sha256=parent['ISA']['code_sha256'],
    control_function_sha256=proof['entries']['control']['ISA']['code_sha256'],
    complete_image_present=True,scalar_control_machine_body_exact=True,
    new_candidate_launch_verified=False,future_grant=False)
(H/'selected-parent-binding.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
