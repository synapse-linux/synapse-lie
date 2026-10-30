# SPDX-License-Identifier: MIT
"""Verify the retained automatic preparation without GPU execution."""
import base64,hashlib,json,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-receipt.json');v=read(H/'result.json');c=read(E/'CURRENT.json')
assert v['passed']and not v['GPU_used']and v['unique_CTests_passed']==38
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*b['binaries'].values(),*b['archives'].values(),*b['objects'].values(),*b['images'].values()]:
 assert sha(R/pin['path'])==pin['sha256'],pin
for name in ['host','resume-build','resume-publication']:
 assert read(H/(name+'-thermal/result.json'))['exit_code']==0,name
for name in ['build','publication']:
 assert read(H/(name+'-thermal/result.json'))['exit_code']==1,name
commands=read(H/'build-commands.json');failed=[x for x in commands if x['actual_exit_code']]
assert len(failed)==1 and failed[0]['label']=='configure-canonical-other-device'and failed[0]['actual_exit_code']==1
assert read(H/'canonical-binding.json')['passed']and len(read(H/'canonical-binding.json')['cases'])==6
assert c['selected_normal_build']['build_root']=='build/q2-ssm-q8-buffer-normal-r584'
assert c['active_runtime']is None and c['active_gpu_window']is None and not c['goal_complete']
assert c['latest_actual_release']['label']=='lie-iq2-global32-model8k-20261030-r589'
assert sha(R/c['r590']['receipt'])==c['r590']['sha256']
p=read(R/'third_party/gufo/qwen-iq2-weight-address.json')['normal_preparation']
assert p['sha256']==c['r590']['sha256']and not p['model_selected']
source=read(H/'parent-sources.raw.json')['files'];name='kernels/hip/qwen_flash/iq2_paired_owner.inc'
assert base64.b64decode(source[name]['base64']).split(b'  constexpr int BK=2',1)[1]==(R/name).read_bytes().split(b'  constexpr int BK=2',1)[1]
for name,item in read(H/'final-sources.raw.json')['files'].items():
 raw=base64.b64decode(item['base64']);assert raw==(R/name).read_bytes()and hashlib.sha256(raw).hexdigest()==item['sha256']
for item in b['binaries'].values():
 with (R/item['path']).open('rb')as f:assert hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()==b['shared_fatbin_sha256']
archive=read(H/'retained-inventory.json');assert len(archive['files'])==8
assert all(x['archive_stream_verified']for x in archive['files'].values())
assert sha(R/archive['archive']['path'])==archive['archive']['sha256']
subprocess.run(['git','diff','--check'],cwd=R,check=True)
summary=dict(passed=True,GPU_used=False,unique_CTests_passed=38,canonical_provider_configs=6,
 numerical_body_metadata_tables_preserved=True,shared_three_product_fatbin=b['shared_fatbin_sha256'],
 archive_stream_verified_files=8,initial_failures_preserved=True,selected_normal_R584_retained=True,
 actual_normal_GPU_gate_pending=True,future_grant=False,broader_goal_complete=False)
(H/'final-checks.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
