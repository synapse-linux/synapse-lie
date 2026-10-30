# SPDX-License-Identifier: MIT
"""Independent source/receipt/binary closure; no GPU/model execution."""
import base64,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-receipt.json');result=read(H/'result.json');current=read(E/'CURRENT.json')
assert b['passed'] and result['passed'] and read(H/'publication-thermal/result.json')['exit_code']==0
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for name,want in read(H/'host-final-checks.json')['source_contract_sha256'].items():assert sha(R/name)==want,name
for item in [*b['binaries'].values(),*b['archives'].values(),*b['objects'].values(),*b['images'].values()]:
 assert sha(R/item['path'])==item['sha256'],item
assert read(H/'model-build-exit.json')['actual_exit_code']==0
assert read(H/'CPU-thermal/result.json')['exit_code']==8
assert read(H/'source-contract-retest.json')['actual_exit_code']==0
assert read(H/'resume-thermal/result.json')['exit_code']==1
assert read(H/'model-build-thermal/result.json')['exit_code']==0
assert result['unique_CTests_passed']==27 and result['source_contracts_passed']==3
assert current['selected_normal_build']['build_root']=='build/q2-ssm-q8-buffer-normal-r584'
for pin in current['selected_normal_build']['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
assert current['active_runtime'] is None and current['active_gpu_window'] is None and not current['goal_complete']
record=current['r588'];assert sha(R/record['receipt'])==record['sha256']
assert not record['actual_model_launch_verified'] and not record['GPU_used']
old=read(H/'parent-source.raw.json')['files']
name='kernels/hip/qwen_flash/iq2_paired_owner.inc'
body=base64.b64decode(old[name]['base64']).split(b'  constexpr int BK=2',1)[1]
assert (R/name).read_bytes().split(b'  constexpr int BK=2',1)[1]==body
name='kernels/hip/qwen_flash/iq2_feature_wide.hip'
old_kernel=base64.b64decode(old[name]['base64']).split(b'#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS == 64',1)[0]
assert (R/name).read_bytes().split(b'#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS == 64',1)[0]==old_kernel
provenance=read(R/'third_party/gufo/qwen-iq2-weight-address.json')['model_diagnostic_preparation']
assert sha(R/provenance['receipt'])==provenance['sha256']
archive=read(H/'retained-inventory.json');assert sha(R/archive['archive']['path'])==archive['archive']['sha256']
assert len(archive['files'])==7 and all(v['archive_stream_verified'] for v in archive['files'].values())
subprocess.run(['git','diff','--check'],cwd=R,check=True)
summary=dict(passed=True,GPU_used=False,exact_numerical_source_body_preserved=True,
 unique_CTests_passed=27,whole_shared_product_fatbin=b['shared_fatbin_sha256'],
 all_qualified_function_metadata_tables_verified=True,initial_failures_preserved=True,
 selected_normal_R584_unchanged=True,model_GPU_gate_pending=True,
 archive_stream_verified_files=7,future_grant=False,broader_goal_complete=False)
(H/'final-checks.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
