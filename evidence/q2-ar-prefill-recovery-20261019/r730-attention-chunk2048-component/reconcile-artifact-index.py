# SPDX-License-Identifier: MIT
"""Preserve the existing flat selected_artifacts fields while correcting stale pins."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
a=read(E/'r720-attention-tagged-normal-model256k/normal-admission.json');p=E/'CURRENT.json';c=read(p)
b=a['qualified_candidate_binaries'];out={}
for role,file_key,hash_key in [('bench','binary','binary_sha256'),('server','server_binary','server_binary_sha256'),('captured','captured_binary','captured_binary_sha256')]:
 pin=b[role]
 with(R/pin['path']).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==pin['sha256']
 out[file_key]=str(R/pin['path']);out[hash_key]=pin['sha256']
out.update(qualification_captured_binary=out['captured_binary'],qualification_captured_binary_sha256=out['captured_binary_sha256'],
 normal_qualification='docs/development/validation/qwen-attention-tagged-normal-model256k-r720-2026-11-05.json',
 delivery_decision=str((E/'r720-attention-tagged-normal-model256k/normal-admission.json').relative_to(R)),
 reference_for_future_experiments='R718 automatic normal qualified by R720 through256K;R654 retained;R730 private operator candidate not selected.')
assert(R/out['normal_qualification']).is_file()
c['selected_artifacts']=out;p.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,flat_artifact_index_preserved=True,new_normal_promotion=False)))
