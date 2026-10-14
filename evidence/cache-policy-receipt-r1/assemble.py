# SPDX-License-Identifier: MIT
"""Bind completed local cache policy HOST campaigns; no model/device execution."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[2]
destination=root/'docs/benchmarks/2026-10-06/read-ahead/cache-policy-host-qualified.json'
assert not destination.exists()


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def tree_hashes(directory):
    result={}
    for path in sorted(directory.rglob('*')):
        assert not path.is_symlink(),path
        if path.is_file():result[str(path.relative_to(root))]=digest(path)
    assert result
    return result


campaigns=[];builds={};raw={};source_bindings={};original=[];gate_original=[]
current_labels=('cache-policy-host-r2','cache-policy-san-r1')
for label in ('cache-policy-host-r1',*current_labels):
    directory=root/'evidence'/label
    proof=json.loads((directory/'result.json').read_text())
    assert proof['exit_code']==0 and proof['sources_unchanged']
    assert not proof['gpu_forward'] and not proof['cpu_model_forward'] and not proof['whole_algorithm_accepted'] and not proof['matched_performance']
    assert all(cmd['exit_code']==0 for cmd in proof['commands'])
    assert len(proof['commands'])==(5 if proof['sanitizers'] else 10)
    source_refs={}
    for name,sha in proof['source_sha256'].items():
        path=root/name if label in current_labels else directory/'source-snapshot'/name
        assert digest(path)==sha,(label,name)
        source_refs[str(path.relative_to(root))]=sha
    if label in current_labels:
        if source_bindings:assert source_bindings==source_refs
        source_bindings=source_refs
    raw.update(tree_hashes(directory))
    configs=('san',) if proof['sanitizers'] else ('debug','release')
    for config in configs:
        build=root/'build'/('cache-policy-'+label+'-'+config)
        if label in current_labels:
            builds.update(tree_hashes(build))
        log=(build/'Testing/Temporary/LastTest.log').read_text()
        summaries=[json.loads(line) for line in log.splitlines() if line.startswith('{"exit_code"')]
        assert len(summaries)==2 and all(s['exit_code']==0 for s in summaries)
        resource=next(s for s in summaries if 'resource_records_compared' in s)
        gate=next(s for s in summaries if 'metadata_operations_compared' in s)
        data=json.loads((directory/(config+'-3.log')).read_text())
        assert len(data)==resource['resource_records_compared']
        assert resource['cases']==(17 if label in current_labels else 16)
        assert resource['original_methods_compiled_with_body_and_decorators_unchanged'] and resource['original_gate_module_loaded_unchanged']
        assert gate['metadata_operations_compared']==2048
        if label in current_labels:
            assert resource['resource_records_compared']==149 and resource['termination_order']==[1,2,1,2,2]
            original.append(resource);gate_original.append(gate)
        for artifact in ('test-cache-policy','test-memory-gate','liblie_core.a','liblie_cache_policy.a','liblie_memory_gate.a'):
            assert (build/artifact).is_file()
    campaigns.append(dict(label=label,result_sha256=digest(directory/'result.json'),
        exit_code=0,current_source=label in current_labels,source_bindings=source_refs,
        commands=proof['commands'],configurations=configs))
assert len(original)==3 and len(gate_original)==3 and len(source_bindings)==15
assert all(x==original[0] for x in original) and all(x==gate_original[0] for x in gate_original)
raw[str(Path(__file__).relative_to(root))]=digest(Path(__file__))
receipt=dict(schema='synapse-lie.cache-policy-host-qualified.v1',
    assembled_at_utc=datetime.now(timezone.utc).isoformat(),
    base_checkpoint=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
    scope='Shared C17 cache resource policy and MemoryGate; explicit HOST metadata and callbacks only',
    qualification=dict(ctest_executions=12,compiler_modes=['gcc-debug','clang-release','gcc-asan-ubsan-lsan'],
        resource_records=447,resource_cases_per_mode=17,gate_operations=6144,
        original_methods=original[0]['original_method_sha256'],
        original_resource_source_sha256=original[0]['original_source_sha256'],
        allocation_and_creator_lifetime_controls=True,leak_detection_enabled=True,
        gpu_visibility_masked=True,shared_c_core_and_libraries_built=True),
    campaigns=campaigns,source_sha256=source_bindings,raw_sha256=raw,build_artifact_sha256=builds,
    accepted=dict(host_policy_metadata=True,gpu_forward=False,cpu_model_forward=False,
        global_cuda_allocator_or_slot_integration=False,whole_algorithm=False,matched_performance=False),
    remaining=['Global native allocator/live memory and initial room after every buffer/slot',
        'Model prefix/request callback integration and retired-cohort runtime/output clipping selection',
        'Shared35/7/2083 buffers, bank layout/transfers and five-slot/converged batching',
        'Original startup warmup and fresh source-bound CUDA model qualification',
        'Whole-algorithm gate and matched uninstrumented PP/TG'])
destination.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(exit_code=0,receipt=str(destination.relative_to(root)),sha256=digest(destination),
    current_source_bindings=len(source_bindings),raw_bindings=len(raw),build_bindings=len(builds),
    ctest_executions=12,resource_records=447,gate_operations=6144)))
