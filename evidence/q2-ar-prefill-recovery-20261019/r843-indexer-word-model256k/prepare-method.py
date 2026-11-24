# SPDX-License-Identifier: MIT
"""Reuse qualified R842 owner machinery for the matched canonical PP/TG curve."""
import ast
import copy
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r842-indexer-word-model-route';LABEL='lie-indexer-word-model256k-20261107-r843'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def function(s,name):
    n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


def main():
    assert not(H/'method-draft.json').exists()
    prior=read(OLD/'window-plan.json');actual=read(OLD/'analysis.json');assert actual['passed']
    assert actual['actual_model_word_dispatches']==12 and actual['external_retirement_passed']
    assert actual['CPU_trace_replay_identical']and actual['all_other_kernel_counts_geometry_unchanged']
    assert actual['output_ID_equality_diagnostic']==[True,True]
    for name in ['launch-window.py','drive-window.py','collect.py','safe-extraction.py','replay.py','observe-live.py']:
        (H/name).write_bytes((OLD/name).read_bytes())
    (H/'collect.py').write_text((H/'collect.py').read_text().replace('complete_model_profiles_collected=True','complete_model_walks_collected=True'))
    (H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(prior['label'],LABEL))
    local={n:f for n,f in prior['local_inputs'].items()if n not in ['indexer-word-model-trace.py','reference-census.json','core-case.py','review.py']}
    local.update({'core-case.py':str((H/'core-case.py').relative_to(R)),
        'review.py':str((H/'review.py').relative_to(R)),
        'walk-review.py':str((H/'walk-review.py').relative_to(R)),
        'reference-frontiers.json':str((E/'r822-q8-compatible-model256k/reference-frontiers.json').relative_to(R))})
    selected=read(E/'r822-q8-compatible-model256k/window-plan.json')
    names=['control-warmup','candidate-warmup','control-a','candidate-a','candidate-b','control-b']
    specs=[dict(name=n,start=2048,maximum=262144,tg=128,candidate=n.startswith('candidate'),
        warmup=n.endswith('warmup'),measured=not n.endswith('warmup'),profiled=False,
        loaded_roles=dict(parent='scorer',candidate='word')if n.startswith('candidate')else dict(parent='native',candidate='scorer'))for n in names]
    p=copy.deepcopy(prior)
    for k in ['previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256',
        'analysis_source_sha256','input_prefix_sha256','profiler_path','profiler_sha256','source_commit']:
        p.pop(k,None)
    p.update(schema='synapse-lie.indexer-word-model256k.v1',label=LABEL,
        predecessor_pending=prior['label'],method_only_draft=True,
        cases=names,case_specs=specs,case_seconds={n:1500 for n in names},
        per_command_seconds=1500,whole_seconds=12000,review_seconds=600,
        local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},
        staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
        expected_identity=selected['expected_identity'],expected_event_counts=selected['expected_event_counts'],
        depths=list(range(2048,262145,2048)),profiler_used=False,model_performance_planned=True,
        same_binary=True,quality_assessed=False,performance_assessed=False,
        all_samples_retained=True,excluded_samples=0,
        measured_frontiers=512,warmup_frontiers=256,actual_model_processes=6,
        comparison_contract=dict(protocol='core-corpus-walk-v2',physical_new_tokens=2048,
            chunk=2048,generated_tokens=128,context_capacity=262273,cache_ram_mb=0,
            live_session_cache=False,restore='auto',process_warmups=2,measured_order='ABBA',
            same_executable_path=True,selected_control='R840 same binary native-mark arm over retained R757',
            baseline_unchanged=True,pointwise_comparison=True,minimum_gain_threshold=None,
            retained_sample_spread=True,profiled_timing_used=False,output_ID_gate=False),
        route_qualification=dict(label=prior['label'],plan_sha256=sha(OLD/'window-plan.json'),
            analysis_sha256=sha(OLD/'analysis.json'),strong_sha256=actual['strong_sha256'],
            release_sha256=actual['release_sha256'],actual_word_calls=12,
            all_other_kernel_counts_geometry_unchanged=True,loaded_images_exact=True),
        source_sha256={f:sha(R/f)for f in local.values()if Path(f).suffix=='.py'},
        hypothesis='Measure the exact qualified word-mask selector only at the final512 queries of256K,while retaining all128 context points and ordinary AR guards;two process warmups then four ABBA walks,no profiler and no interpolation.',
        authorization='Standing owner .157 optimization test authorization,CPU100C,GLM off,owner-waived FDs/ports. Six original-Q2 canonical walks including two predeclared warmups and four measured ABBA,then independent review,strong closure/release/external scans. No build/install/tuning/conversion/model hash/cleanup/default change/future grant.')
    source=(OLD/'window-runner.py').read_text()
    body=function(source,'stage_bundle');at=body.index('    if set(expected) != ');end=body.index(':\n',at)
    source=source.replace(body,body[:at]+'    if set(expected) != '+repr(set(local))+body[end:])
    body=function(source,'validate_scope');node=next(n for n in ast.parse(body).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
    keys=set(ast.literal_eval(node.value));keys-=set(prior)-set(p)
    keys.update(['depths','expected_event_counts','profiler_used','model_performance_planned','comparison_contract','route_qualification','actual_model_processes','measured_frontiers','warmup_frontiers','all_samples_retained','excluded_samples'])
    expected={k:p[k]for k in sorted(keys)};at=body.index('    expected=');end=body.index('\n',at)
    source=source.replace(body,body[:at]+'    expected='+repr(expected)+body[end:])
    (H/'window-runner.py').write_text(source)
    for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
    (H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_used=False,profiler_used=False,model_processes=6,measured_frontiers=512,warmup_frontiers=256,staged_files=len(local))))


if __name__=='__main__':main()
