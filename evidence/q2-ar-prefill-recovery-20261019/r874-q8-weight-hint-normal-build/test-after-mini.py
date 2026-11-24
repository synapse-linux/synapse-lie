# SPDX-License-Identifier: MIT
"""Exercise local ordering/refusal paths; no command or target access is allowed."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('one_build_after_Mini',H/'after-mini.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ast.parse((H/'after-mini.py').read_bytes())
collector=dict(pid=314306,start_ticks=29841016,plan_sha256=m.MINI_SHA)
events=[dict(event='collection_command_complete',name=name,actual_exit_code=0)
        for name in('collect','summary')]+[dict(event='terminal_evidence_collected')]
verified=dict(passed=True,inventory_verified=True,external_passed=True,plan_sha256=m.MINI_SHA)
summary=dict(plan_sha256=m.MINI_SHA,passed_tasks=0)
controls=[]


def write(directory,values):
    for name,value in values.items():
        path=directory/name
        if name.endswith('.jsonl'):
            path.write_text(''.join(json.dumps(row)+'\n'for row in value))
        else:path.write_text(json.dumps(value))


with tempfile.TemporaryDirectory(prefix='lie-after-Mini-ready-')as temporary:
    directory=Path(temporary)
    def absent(_row):return None
    def live(_row):return collector
    allowed,state=m.ready(directory,collector,live)
    assert not allowed and state=='ORIGINAL_MINI_COLLECTOR_LIVE'
    controls.append('live_collector_prevents_followup')
    allowed,state=m.ready(directory,collector,absent)
    assert not allowed and 'INCOMPLETE' in state
    controls.append('missing_collection_does_not_infer_remote_death')
    original={'collection-verification.json':verified,'task-summary.json':summary,
              'completion-driver-events.jsonl':events}
    write(directory,original)
    assert m.ready(directory,collector,absent)[0]
    controls.append('collected_failed_tasks_do_not_get_relabelled_or_retried')
    for kind in('bad_inventory','bad_external','wrong_verification_plan','wrong_summary_plan',
                'failed_collect','failed_summary','boolean_exit','duplicate_collect',
                'missing_final_event','missing_collect'):
        bad=copy.deepcopy(original)
        if kind=='bad_inventory':bad['collection-verification.json']['inventory_verified']=False
        if kind=='bad_external':bad['collection-verification.json']['external_passed']=False
        if kind=='wrong_verification_plan':bad['collection-verification.json']['plan_sha256']='0'*64
        if kind=='wrong_summary_plan':bad['task-summary.json']['plan_sha256']='0'*64
        if kind=='failed_collect':bad['completion-driver-events.jsonl'][0]['actual_exit_code']=1
        if kind=='failed_summary':bad['completion-driver-events.jsonl'][1]['actual_exit_code']=1
        if kind=='boolean_exit':bad['completion-driver-events.jsonl'][0]['actual_exit_code']=False
        if kind=='duplicate_collect':bad['completion-driver-events.jsonl'].insert(1,copy.deepcopy(events[0]))
        if kind=='missing_final_event':bad['completion-driver-events.jsonl'].pop()
        if kind=='missing_collect':bad['completion-driver-events.jsonl'].pop(0)
        write(directory,bad)
        try:m.ready(directory,collector,absent)
        except AssertionError:controls.append(kind)
        else:raise AssertionError('Unsafe collection accepted: '+kind)
    write(directory,original)
    (directory/'collection-verification.json').write_text('{')
    try:m.ready(directory,collector,absent)
    except json.JSONDecodeError:controls.append('partial_write_is_uncertain_not_ready')
    else:raise AssertionError('Partial collection accepted')


def workflow(kind):
    with tempfile.TemporaryDirectory(prefix='lie-after-Mini-flow-')as temporary:
        home=Path(temporary);mini=home/'mini';mini.mkdir()
        monitor=b'# CPU-only method fixture, never executed\n'
        (mini/'completion-monitor.py').write_bytes(monitor)
        launch=dict(collector,source_sha256=hashlib.sha256(monitor).hexdigest())
        (mini/'completion-driver-launch.json').write_text(json.dumps(launch))
        (home/'after-mini-inputs.json').write_text('{}')
        if kind=='duplicate':(home/'after-mini-start.json').write_text('{}')
        called=[];emitted=[];observations=iter([(False,'COLLECTOR_STILL_LIVE'),(True,'COLLECTED')])
        def command(name,script,seconds,expected):
            called.append((name,script))
            if kind=='freeze_failure'and name=='freeze':return 75
            if kind=='build_failure'and name=='build':return 1
            if kind=='collect_failure'and name=='collect':return 1
            return 0
        def pin(_expected,package=False):
            if kind=='changed_source':raise AssertionError('Source changed')
        with (patch.object(m,'H',home),patch.object(m,'MINI',mini),
              patch.object(m,'pins',side_effect=pin),patch.object(m,'exact_identity',return_value=collector),
              patch.object(m,'ready',side_effect=lambda *_args:next(observations)),
              patch.object(m,'command',side_effect=command),
              patch.object(m,'emit',side_effect=lambda name,**values:emitted.append((name,values))),
              patch.object(m.time,'sleep'),patch.object(m.signal,'signal'),
              patch.object(m.subprocess,'Popen',side_effect=AssertionError('No child allowed in method check')),
              patch.dict(os.environ,{k:'-1'for k in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')})):
            if kind in('duplicate','changed_source'):
                try:m.main()
                except AssertionError:pass
                else:raise AssertionError('Invalid source or duplicate follow-up accepted')
                assert called==[]
            else:
                code=m.main()
                if kind=='freeze_failure':
                    assert code==75 and called==[('freeze','freeze-build.py')]
                else:
                    assert called==[('freeze','freeze-build.py'),('build','drive-build.py'),
                                   ('collect','collect-build.py')]
                    assert code==(1 if kind in('build_failure','collect_failure')else 0)
                    final=emitted[-1][1]
                    assert final['model_request_started']is False and final['normal_artifact_promoted']is False
                assert emitted[0][1]['remote_operation']is False
        controls.append('flow_'+kind)


for kind in('success','freeze_failure','build_failure','collect_failure','duplicate','changed_source'):
    workflow(kind)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
result=dict(passed=True,CPU_only=True,remote_access=False,new_GPU_work=False,
    actual_build_or_collection_launched=False,actual_CMake_or_CTest_executed=False,
    local_control_cases=len(controls),control_cases=controls,
    source_sha256={n:sha(H/n)for n in('after-mini.py','test-after-mini.py')},future_grant=False)
(H/'after-mini-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
