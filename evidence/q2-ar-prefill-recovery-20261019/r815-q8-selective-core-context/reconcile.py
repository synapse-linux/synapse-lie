# SPDX-License-Identifier: MIT
"""Reconcile saved actual callers, qualified operator cells and C17 controls."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
CAMPAIGN=OUT.parent


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    rows={}
    verification=CAMPAIGN/'r758-q8-cu-normal-model256k/verification.json'
    v=json.loads(verification.read_text())
    assert v['passed'] and v['external_passed'] and v['actual_launch_exit']==0
    source_root=CAMPAIGN/'r758-q8-cu-normal-model256k/lie-q8-cu-normal-model256k-20261105-r758'
    strong_path=source_root/'strong-closure.json'
    assert sha(strong_path)==v['strong_sha256']
    strong=json.loads(strong_path.read_text())
    assert strong['passed'] and strong['independent_review_exit_code']==0
    expected={'indexer.k':(2560,128),'indexer.q':(2560,512),'shared.down':(640,2560)}
    for name in ('4-control-a.jsonl','5-candidate-a.jsonl'):
        path=source_root/name
        assert sha(path)==strong['artifact_hashes'][name]
        catalogs=[]
        for line in path.open():
            last=json.loads(line)
            if last.get('event')=='kernel_dispatch':catalogs.append(last['kernel_plan'])
        assert last==dict(event='complete',exit_code=0) and len(catalogs)==1
        catalog=catalogs[0]
        assert catalog['supported'] and catalog['host_dispatch_observed']
        selected=[e for e in catalog['entries'] if e['phase']=='decode' and e['name'] in expected]
        assert len(selected)==3
        for entry in selected:
            assert (entry['k'],entry['m'])==expected[entry['name']]
            assert entry['storage_type']==8 and entry['dispatch_count']>0
            assert int(entry['observed_route_mask'],16)==1<<2
        rows[name]=dict(sha256=sha(path),entries=selected,
            host_catalog_alone_is_GPU_launch_proof=False)
    operator=CAMPAIGN/'r806-q8-generic-cu-operator/analysis.json'
    result=json.loads(operator.read_text())
    assert result['passed'] and result['local_complete_array_replay_identical']
    cells=result['selective_positive_followup']
    assert {(e['M'],e['K'],e['route']) for e in cells}=={
        (128,2560,'eager'),(128,2560,'graph'),(512,2560,'graph'),(2560,640,'graph')}
    assert all(e['both_order_strata_faster'] for e in cells)
    controls={}
    for mode in ('plain-bound','sanitized-bound'):
        record=OUT/mode/'verification.json'
        data=json.loads(record.read_text())
        assert data['passed'] and data['policy']['policy_cases']==4800
        assert data['policy']['observer_cases']==256
        assert data['original_graph_order_and_fault_controls_passed']
        assert data['original_matrix_catalog_contract_passed']
        for name,pin in data['source_inputs'].items():assert sha(ROOT/name)==pin['sha256']
        thermal=OUT/(mode+'-thermal')/'result.json'
        t=json.loads(thermal.read_text())
        assert t['exit_code']==0 and max(t['peak_c'].values())<98
        controls[mode]=dict(verification_sha256=sha(record),thermal_sha256=sha(thermal),
            actual_commands=data['actual_commands'],peak_c=t['peak_c'],
            policy=data['policy'],failed_residency=data['failed_residency'])
    spec=importlib.util.spec_from_file_location('caller_compose',
        ROOT/'tools/qualification/q8-generic-cu-model-compose.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    parent=CAMPAIGN/('r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/'
        'workspace/canonical-executor.cpp')
    generated,proof=module.compose(parent.read_bytes())
    (OUT/'private-executor.cpp').write_bytes(generated)
    (OUT/'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    analysis=dict(schema='lie.q8-selective-core-context.v1',passed=True,
        scope='Shared C17 route context, exact-envelope source binding and host controls only',
        source_catalog_receipt_sha256=sha(verification),reached_role_evidence=rows,
        prior_operator_result_sha256=sha(operator),qualified_consumer_cells=cells,
        controls=controls,private_model_composition=proof,
        graph_context_contract_verified=True,per_operation_HIP_capture_query_added=False,
        explicit_pre_dispatch_plan_admission_and_fingerprint_verified=True,
        source_method_sha256=sha(Path(__file__).resolve()),
        graph_capture_module_initialization=False,unprepared_capture_falls_back=True,
        failed_module_or_enqueue_does_not_fall_back=True,
        numerical_algorithm_or_weight_format_changed=False,
        CTest_executed=False,HIP_build_or_GPU_work=False,actual_model_route_verified=False,
        current_model_performance_measured=False,normal_model_promoted=False,
        selected_normal='R757',MTP_optimization='paused',latest_actual_release='R814',
        next='Import exact R805 numerical object; masked host/caller/key/ABI/image build, '
             'then one bounded selected-R757 model comparison and actual route verification.',
        future_grant=False)
    (OUT/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    print(json.dumps({k:v for k,v in analysis.items() if k not in (
        'controls','reached_role_evidence','qualified_consumer_cells','private_model_composition')}))


if __name__=='__main__':main()
