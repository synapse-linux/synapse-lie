# SPDX-License-Identifier: MIT
"""Publish actual host tests and explicitly pending original-model gates."""
import base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
tests=read(H/'integration-tests.json');build=read(H/'build-receipt.json')
assert tests['passed']and build['passed']and len(tests['tests'])==5
assert [x['actual_exit_code']for x in build['commands']]==[0]*21
assert read(H/'integration-thermal/result.json')['exit_code']==8
for phase in ('residency-thermal','source-retry-thermal','model-build-thermal'):
    assert read(H/phase/'result.json')['exit_code']==0
assert not build['GPU_used']and not build['actual_model_launch_verified']
for p,digest in tests['source_sha256'].items():assert sha(R/p)==digest
source=(H/'qualified-loan-validator.c').read_text()
source=source.replace('#include "attention-query-group.h"','#include "lie/qwen_attention_view.h"')
for a,b in [('lie_diag_attention_query_group_plan_make','lie_qwen_attention_view_plan_make'),
            ('lie_diag_attention_query_group_view','lie_qwen_attention_view'),
            ('lie_diag_attention_query_group_plan','lie_qwen_attention_view_plan')]:source=source.replace(a,b)
assert source==(R/'src/models/qwen_attention_view.c').read_text()
component=R/'docs/development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json'
assert sha(component)=='74e4e8e23394dd5d4ab9b9e29e1f9ea49b52a025ad1fbdd901b0a5ce86616bad'
for pin in [*build['archives'].values(),*build['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
parent=read(E/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
provenance=dict(**{'SPDX-License-Identifier':'MIT'},source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
 parent_provenance='third_party/gufo/qwen-attention-wave-staging-private-r638.json',
 component_receipt=str(component.relative_to(R)),component_receipt_sha256=sha(component),
 component_GPU_numerics_verified=True,original_model_GPU_launch_verified=False,
 original_model_performance_assessed=False,normal_default_changed=False,
 arithmetic_changed=False,precision_changed=False,numerical_GPU_object_recompiled=False,
 first_party_C17_ownership=['borrowed view/one validator','existing late-V phase eligibility','single-producer submit'],
 qualified_candidate_image=build['candidate_image']['sha256'],source_sha256=tests['source_sha256'],
 notices=['third_party/gufo/LICENSE','third_party/gufo-NOTICE'])
(R/'third_party/gufo/qwen-attention-wave-model-private-r640.json').write_text(json.dumps(provenance,indent=2)+'\n')
receipt_path=R/'docs/development/validation/qwen-attention-wave-model-preparation-r640-2026-10-31.json'
report='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-WAVE-MODEL-PREPARATION-R640.md'
receipt=dict(schema='lie.private_attention_model_preparation.v1',passed=True,
 GPU_used=False,model_inference=False,model_performance_assessed=False,
 actual_model_launch_verified=False,actual_loaded_residency_verified=False,
 normal_default_changed=False,selected_normal='R627',MTP_paused=True,future_grant=False,
 report=report,report_sha256=sha(R/report),component_receipt=str(component.relative_to(R)),
 component_receipt_sha256=sha(component),CPU_CTests=tests['tests'],
 initial_failure=dict(actual_ctest_exit=8,reason=tests['initial_failure'],
   original_sources_preserved=True,only_failed_source_test_repeated=True),
 validator_body_exact_after_name_include_substitution=True,
 existing_warning='Unchanged HC max_half_cols size_t to uint32_t narrowing',
 host_GPU_residency_compile=read(H/'residency-proof.json'),
 all36_selected_GPU_images_exact=build['all36_selected_GPU_images_exact'],
 qualified_R639_full_image_exact=build['qualified_R639_full_image_exact'],
 shared_bench_server_captured_fatbin=build['shared_bench_server_captured_fatbin'],
 numerical_GPU_object_recompiled=False,binaries=build['binaries'],
 build_commands_passed=len(build['commands']),build_receipt_sha256=sha(H/'build-receipt.json'),
 source_sha256=tests['source_sha256'],local_CPU_limit_C=98,sampled_CPU_peak_C=89.75,
 open_gates=['actual native/private original-model launches and equal residency',
  'unprofiled matched PP2048/chunk2048/TG128 C1 AR corpus walk through256K',
  'all saved per-context/order output review,closure and external replay',
  'normal admission only after model result'],
 no_current_owned_GPU_job=True)
receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
state=read(E/'CURRENT.json');release=state['latest_release']
assert release['release_sha256']=='5d358030a34ff46fb02eecde2a22c6b043a139f95862c6ac146dfe996b582e62'
next_step=('Qualify the built R640 shared C17 private attention caller on the original model: '
 'separate native/late-V launch and equal-residency traces,then matched cache-off '
 'PP2048/chunk2048/TG128 C1AR warmup/ABBA corpus walks through256K. '
 'Existing late-V start>=65536 only; earlier prefixes/AR unchanged. '
 'Retain all small gains,opposing signs and R639 identical-mask counterevidence. '
 'No normal admission until model result;MTP remains paused.')
state['r640']=dict(status='SHARED_C17_MODEL_CALLER_BUILT_FIVE_HOST_TESTS_PASS_GPU_MODEL_PENDING',
 receipt=str(receipt_path.relative_to(R)),receipt_sha256=sha(receipt_path),
 GPU_used=False,model_inference=False,CPU_CTests=5,build_commands_passed=21,
 qualified_R639_GPU_object_recompiled=False,normal_default_changed=False,next=next_step)
state['latest_completed_block']='R640 shared C17 model entry built and host-tested;actual model GPU qualification pending'
for field in ('next','next_action','current_work'):state[field]=next_step
for field in ('active_gpu_window','active_runtime'):state[field]=None
state['owned_gpu_work_remaining']=False
state['latest_test_visibility']=dict(
 index='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
 latest_host_integration='R640:five actual host contracts and three linked clients; no model GPU benchmark',
 latest_GPU_operator='R639:101117952 bit-exact elements and 96 retained timing samples',
 latest_original_model='R636:PP2048/TG128 C1 AR through256K; global32 remains OFF',
 latest_accepted_normal_delivery='R628:selected R627',
 pending='R640 original-model launch/residency/PP/TG qualification')
(H/'publication-method-note.json').write_text(json.dumps(dict(
 initial_inventory_included_live_publication_telemetry=True,
 initial_script_and_inventory_preserved=True,
 correction='Exclude active publication/verification telemetry from the retained input inventory',
 runtime_or_numerical_sources_changed=False),indent=2)+'\n')
(E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
keep=read(R/'build/KEEP-CURRENT.json')
keep['private_attention_wave_model_R640']=dict(path='build/attention-wave-model-r640',
 contract_build='build/attention-wave-model-contract-r640',
 receipt=str(receipt_path.relative_to(R)),original_model_GPU_test_pending=True,
 normal_default_changed=False,binaries=build['binaries'])
if 'build/attention-wave-model-r640'not in keep['retain_active_candidate_builds']:
    keep['retain_active_candidate_builds'].append('build/attention-wave-model-r640')
(R/'build/KEEP-CURRENT.json').write_text(json.dumps(keep,indent=2)+'\n')
# Raw text bytes, including blank EOFs and failure messages, remain untouched.
# Wrappers make retained logs whitespace-safe without rewriting evidence.
raw=[]
for p in sorted(H.glob('*.log'))+sorted(H.glob('*-thermal/command.log')):
    if p.relative_to(H).parts[0].startswith(('publication','verify')):continue
    payload=p.read_bytes();wrapper=p.with_name(p.name+'.raw.json')
    wrapper.write_text(json.dumps(dict(source=str(p.relative_to(R)),bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),encoding='base64',
        data=base64.b64encode(payload).decode()),indent=2)+'\n')
    assert base64.b64decode(read(wrapper)['data'])==payload
    raw.append(dict(source=str(p.relative_to(R)),wrapper=str(wrapper.relative_to(R))))
files=[]
for p in sorted(H.rglob('*')):
    if not p.is_file() or p.name in ('retained-text-inventory.json','publication-check.json'):continue
    relative=p.relative_to(H)
    if len(relative.parts)>1 and relative.parts[0].startswith(('publication','verify')):continue
    if p.suffix not in ('.py','.json','.xml','.initial','.c','.txt','.jsonl'):continue
    if p.name=='model-executor.cpp'or p.stat().st_size>150000:continue
    if p.suffix=='.jsonl'and p.name!='temperatures.jsonl':continue
    files.append(dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)))
(H/'retained-text-inventory.json').write_text(json.dumps(dict(files=files,raw_wrappers=raw,
 no_executable_GPU_image_or_model_payload_in_Git=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_CTests=5,build_commands=21,
 model_GPU_benchmark_pending=True,receipt=str(receipt_path.relative_to(R)),
 receipt_sha256=sha(receipt_path),small_text_files=len(files))))
