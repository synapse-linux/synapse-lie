# SPDX-License-Identifier: MIT
"""Freeze the balanced HC implementation and its unexecuted device gates."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-hc-moe-balanced-r566'
read=lambda p:json.loads(p.read_text())
body=lambda d:json.dumps(d,indent=2)+'\n'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
b,isa,q,intake=(read(H/n)for n in ('build-result.json','ISA-proof.json','qualifier-result.json','intake.json'))
assert all(x['passed']and not x['GPU_used']for x in (b,isa,q,intake))
assert isa['source_and_build_receipt_sha256']==sha(H/'build-result.json')
for n,d in q['source_sha256'].items():assert sha(R/n)==d,n
assert sha(R/q['fixture']['path'])==q['fixture']['sha256']
assert sha(R/q['object']['path'])==q['object']['sha256']
assert all(c['actual_exit_code']==0 for c in b['commands']+q['commands'])
thermal=[read(H/n/'result.json')for n in ('build-thermal','fixture-thermal','intake-thermal')]
assert all(t['exit_code']==t['child_exit_code']==0 and t['reason']is None for t in thermal)
peak=max(v for t in thermal for v in t['peak_c'].values());assert peak<98
assert isa['all12_previous_functions_and_complete_metadata_exact'] and isa['selected_R509_producer_body_and_metadata_exact']
assert read(H/'first-ISA-failure.json')['actual_exit_code']==1
logs={}
for p in sorted(H.rglob('*.log')):
    raw=p.read_bytes();logs[str(p.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'logs.raw.json').write_text(body(dict(encoding='base64-original-bytes',GPU_used=False,logs=logs)))
files=['candidate.o','gpu/lie-hc-moe-balanced-qualify','host/hc-moe-balanced-body.inc',
    'host/actual-balanced-entry.inc','host/actual-balanced-entry.cpp','host/actual-balanced-graph.cpp',
    'host/hc-moe-wave-scale-graph.inc','host/source-proof.json']
pins={n:sha(B/n)for n in files};archive=H/'qualified-objects-fixture.tar.zst'
assert not archive.exists()
subprocess.run(['tar','-I','zstd -3 -T1','-cf',str(archive),'-C',str(B),*files],check=True)
p=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
seen={}
with tarfile.open(fileobj=p.stdout,mode='r|')as tar:
    for member in tar:
        assert member.isfile()and member.name in pins and member.name not in seen
        seen[member.name]=hashlib.file_digest(tar.extractfile(member),'sha256').hexdigest()
assert p.wait()==0 and seen==pins
resources={r:dict(packets=x['ISA']['instruction_packets'],VGPR=x['metadata']['.vgpr_count'],
    SGPR=x['metadata']['.sgpr_count'],LDS=x['metadata']['.group_segment_fixed_size'],
    scratch=x['metadata']['.private_segment_fixed_size'],kernarg=x['metadata']['.kernarg_segment_size'])for r,x in isa['resources'].items()}
record=dict(passed=True,state='BALANCED_HC_PRODUCER_HOST_ISA_QUALIFIER_READY_GPU_PENDING',
    GPU_used=False,model_inference=False,normal_default_changed=False,quality_assessed=False,
    hypothesis=intake['axis'],target=intake['target'],complete_phase_intake_sha256=sha(H/'intake.json'),
    native_wave_values=intake['native_wave_values'],candidate_wave_values=intake['candidate_wave_values'],
    logical_input_output_footprints_unchanged=True,new_precision_narrowing=False,new_quantization=False,
    later_residual_normalization_half_injection_and_barriers_unchanged=True,
    exact_reversible_single_stage_source_replacement=True,original_borrowed_C17_binding_and_alias_rules=True,
    selected_R509_producer_body_and_metadata_exact=True,all12_previous_functions_and_metadata_exact=True,
    resources=resources,original_four_barriers=True,original_112byte_16argument_ABI=True,
    actual_CTests=12,normal_ASan_UBSan_LSan=True,host_CTests=8,reader_CTests=4,
    map_checks_per_run=2560,wrong_maps_rejected_per_run=4,actual_binding_and_graph_entry_checks=True,
    actual_GPU_numerics_qualified=False,actual_GPU_graph_and_loaded_image_verified=False,performance_measured=False,
    planned_GPU=dict(cases=12,full_array_pairs=96,encoded_FP64_witnesses=737856,changed_input_graph_replays=3,
        graph_nodes=2,actual_arguments=32,actual_pointers=22,complete_loaded_image_roles=2,raw_image_count=1,
        continuations=2,warmup_pairs=2,measured_pairs=6,timed_complete_array_checks=32),
    fixture=q['fixture'],object=q['object'],image=q['image'],symbols=q['symbols'],masked_preflight=q['masked_preflight'],
    complete_linked_image_exact=True,source_sha256=q['source_sha256'],
    source_composition=b['source_composition'],ISA_proof_sha256=sha(H/'ISA-proof.json'),
    accepted_historical_host_CMake_test_append_reconciled=isa['accepted_host_test_only_source_reconciliation'],
    first_audit_failure_preserved=True,CPU_peak_c=peak,CPU_limit_c=98,GPU_visibility='masked',max_jobs=2,nice=10,
    archived_artifacts=pins,archive=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,stream_verified=True),
    dynamic_occupancy_measured=False,achieved_bandwidth=None,measured_bandwidth_ceiling=None,
    normal_selected='R509/R520',MTP_optimization_paused=True,future_grant=False)
dest=R/'docs/development/validation/qwen-hc-moe-balanced-preparation-2026-10-29.json';dest.write_text(body(record))
state=read(H.parent/'CURRENT.json')
state['latest_completed_block']='R566 P05 balanced HC expert producer built:8normal/sanitizer +4reader CTests,all2560owners exact,selectedR509body/all12parentfunctions exact,91VGPR/20992LDS/4barriers unchanged;complete96pair/FP64/graph qualifier ready,GPU pending.'
state['next']='P05:freeze and run the complete R566 balanced HC GPU numerical/graph/image/FP64/timing gate against the selected issue-fence control. No model comparison before component evidence;normalR509/R520 and MTPpause stay.'
state['r566']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),GPU_used=False,normal_default_changed=False)
(H.parent/'CURRENT.json').write_text(body(state))
print(json.dumps(dict(passed=True,fixture=q['fixture'],resources=resources,CPU_peak_c=peak,
    archive_bytes=archive.stat().st_size,GPU_used=False)),flush=True)
