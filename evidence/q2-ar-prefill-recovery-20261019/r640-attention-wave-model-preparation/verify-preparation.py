# SPDX-License-Identifier: MIT
"""Check all retained actual-test statements and raw wrapper bytes."""
import base64,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
inventory=read(H/'retained-text-inventory.json')
for pin in inventory['files']:
    assert sha(R/pin['path'])==pin['sha256'],pin['path']
for pin in inventory['raw_wrappers']:
    wrapper=read(R/pin['wrapper']);data=base64.b64decode(wrapper['data'])
    assert data==(R/pin['source']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==wrapper['sha256']
receipt=read(R/'docs/development/validation/qwen-attention-wave-model-preparation-r640-2026-10-31.json')
assert receipt['passed']and len(receipt['CPU_CTests'])==5
assert not receipt['model_inference']and not receipt['model_performance_assessed']
assert not receipt['actual_model_launch_verified']and not receipt['normal_default_changed']
assert sha(R/receipt['report'])==receipt['report_sha256']
assert sha(H/'build-receipt.json')==receipt['build_receipt_sha256']
for pin in receipt['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
for path,digest in receipt['source_sha256'].items():assert sha(R/path)==digest
state=read(E/'CURRENT.json')
assert state['latest_release']['release_sha256']=='5d358030a34ff46fb02eecde2a22c6b043a139f95862c6ac146dfe996b582e62'
assert state['active_runtime']is None and state['active_gpu_window']is None
assert not state['owned_gpu_work_remaining']and not state['r640']['GPU_used']
assert not state['goal_achieved']
for doc in [R/receipt['report'],
 R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
 R/'README.md',R/'docs/QWEN-ATTENTION-FIXED-CONTRACT.md']:
    for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
        if target.startswith(('http://','https://','#','mailto:')):continue
        assert (doc.parent/target.split('#')[0]).exists(),(doc,target)
result=dict(passed=True,retained_text_files_verified=len(inventory['files']),
 raw_wrappers_verified=len(inventory['raw_wrappers']),actual_host_CTests=5,
 model_GPU_benchmark_pending=True,normal_default_changed=False)
(H/'publication-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
