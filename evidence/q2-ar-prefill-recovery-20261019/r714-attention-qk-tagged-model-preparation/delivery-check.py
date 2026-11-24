# SPDX-License-Identifier: MIT
"""Reconcile source/build/CPU proof without substituting it for GPU inference."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=read(H/'build-receipt.json');p=read(H/'publication-check.json');k=read(H/'linked-residency-proof.json')
assert b['passed']and p['passed']and k['passed']
assert sha(H/'build-receipt.json')==p['build_receipt_sha256']
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
assert sha(D/'ATTENTION-QK-TAGGED-MODEL-PREPARATION-R714.md')==p['report_sha256']
validation=R/'docs/development/validation/qwen-attention-qk-tagged-model-preparation-r714-2026-11-01.json'
assert sha(validation)==p['validation_sha256'];v=read(validation)
for source,digest in v['source_sha256'].items():assert sha(R/source)==digest,source
for pin in [*b['binaries'].values(),*b['archives'].values(),b['qualified_object'],b['qualified_image']]:assert sha(R/pin['path'])==pin['sha256']
assert v['CTests']==16 and v['selected_HC_panel_source_and_flags_preserved']
assert v['model_caller_built_and_linked']and not v['model_caller_GPU_execution_verified']
assert not v['GPU_used']and not v['model_PP_TG_measured']and not v['default_enabled']
assert k['actual_stored_stub_mutant_rejected']and k['early_and_late_verified']
assert len(b['compiler_key_handle_proof'])==4
current=read(E/'CURRENT.json');old=json.loads(subprocess.check_output(['git','show','HEAD:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],cwd=R))
for key in ['latest_release','selected_normal_build','latest_model_qualification']:
 assert current[key]==old[key],key
assert current['active_gpu_window'] is current['active_window'] is None
assert read(H/'preparation-retention.json')['passed']
for stem in ['host-r2','build-r4','linked','publication','retention']:
 assert read(H/(stem+'-thermal')/'result.json')['exit_code']==0
for source in [R/'README.md',D/'README.md',D/'LATEST-EXPERIMENT-TESTS.md']:
 text=source.read_text();assert 'R714'in text and 'R713'in text and 'pending'in text
out=dict(passed=True,GPU_used=False,CPU_only=True,source_build_proofs_reverified=True,
 CTests=16,all37normal_images_exact=True,qualified_R713_image_exact=True,
 selected_HC_panel_preserved=True,actual_linked_handle_key_tested=True,model_caller_built_and_linked=True,
 actual_model_GPU_launch_verified=False,model_PP_TG_measured=False,selected_normal='R654',
 original_reference_and_release_unchanged=True,model_gate_pending=True,future_grant=False)
(H/'delivery-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
