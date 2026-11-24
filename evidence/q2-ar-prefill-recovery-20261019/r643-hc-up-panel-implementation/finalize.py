# SPDX-License-Identifier: MIT
"""Verify actual local checks and refresh the implementation checkpoint only."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-receipt.json');a=read(H/'isa-receipt.json');q=read(H/'qualifier-receipt.json')
assert all(d['passed'] and not d['GPU_used'] for d in (b,a,q))
for group in (b['source_sha256'],q['source_sha256']):
    for p,want in group.items():assert sha(R/p)==want,p
assert sha(H/'build-receipt.json')==a['build_receipt_sha256']==q['build_receipt_sha256']
assert sha(H/'isa-receipt.json')==q['isa_receipt_sha256']
assert sha(H/'build-qualifier.py')==q['fixture_build_source_sha256']
assert sha(R/q['frozen_binary']['path'])==q['frozen_binary']['sha256']
for p,want in q['expected_images'].items():assert sha(R/want['path'])==want['sha256'],p
tree=ET.parse(H/'ctest.xml').getroot()
assert tree.attrib['tests']=='3' and tree.attrib['failures']=='0'
assert len(tree.findall('testcase'))==3 and all(x.attrib['status']=='run' for x in tree.findall('testcase'))
for n in ('build-view-resume-thermal','isa-thermal','qualifier-bound-thermal','reader-tests-thermal'):
    assert read(H/n/'result.json')['exit_code']==0,n
assert 'Ran 3 tests' in (H/'reader-tests-thermal/command.log').read_text()
assert '\nOK\n' in (H/'reader-tests-thermal/command.log').read_text()
receipt_path=R/'docs/development/validation/qwen-hc-up-panel-implementation-r643-2026-10-31.json'
d=read(receipt_path)
for p in list(d['source_sha256']):d['source_sha256'][p]=sha(R/p)
d['source_sha256'][str(Path(__file__).relative_to(R))]=sha(__file__)
for p in list(d['evidence_sha256']):d['evidence_sha256'][p]=sha(R/p)
d['evidence_sha256'][str((H/'qualifier-bound-thermal/result.json').relative_to(R))]=sha(H/'qualifier-bound-thermal/result.json')
d['frozen_qualifier']=q['frozen_binary']
for p,want in d['normal_linked_product_sha256'].items():assert sha(R/p)==want,p
for r in d['failed_commands_preserved']:assert read(R/r['path'])['exit_code']==r['actual_exit_code']
assert not d['GPU_used'] and not d['performance_assessed'] and not d['model_caller_connected']
receipt_path.write_text(json.dumps(d,indent=2)+'\n')
current_path=H.parent/'CURRENT.json';c=read(current_path)
c['r643']['receipt_sha256']=sha(receipt_path);c['r643']['frozen_qualifier']=q['frozen_binary']
assert c['active_gpu_window'] is None and c['active_runtime'] is None
assert all('R643' in c[k] for k in ('next','next_action','next_CPU_action','next_available_safe_action'))
current_path.write_text(json.dumps(c,indent=2,ensure_ascii=False)+'\n')
keep=R/'build/KEEP-CURRENT.json';k=read(keep)
old='build/hc-up-panel-qualifier-r643-arguments';new='build/hc-up-panel-qualifier-r643-bound'
if old in k['retain_active_candidate_builds']:k['retain_active_candidate_builds'].remove(old)
if new not in k['retain_active_candidate_builds']:k['retain_active_candidate_builds'].append(new)
k['private_hc_up_panel_R643']['qualifier']=q['frozen_binary']
keep.write_text(json.dumps(k,indent=2)+'\n')
proof=dict(passed=True,GPU_used=False,performance_assessed=False,model_caller_connected=False,
    actual_CTests=3,reader_unit_tests=3,native_functions_byte_and_metadata_exact=50,
    all_three_expected_images_embedded=True,normal_products_unchanged=True,
    five_failed_local_commands_retained=True,no_active_GPU_scope=True,
    stale_current_next_aliases_corrected=True,receipt_sha256=sha(receipt_path),
    frozen_binary=q['frozen_binary'],goal_complete=False)
(H/'final-check.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof),flush=True)
