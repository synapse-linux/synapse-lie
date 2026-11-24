# SPDX-License-Identifier: MIT
"""Synthetic CPU protocol controls; never evidence of a GPU kernel execution."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


with contextlib.redirect_stdout(io.StringIO()):
    old=module('historical_q2_complete_CPU_controls',HERE/'test-q2-code-reuse-review.py')
reader=module('q2_feature64_CPU_protocol',HERE/'review-q2-feature64.py')
refused=[]


def reject(name,callback):
    try:callback()
    except (AssertionError,KeyError,ValueError,TypeError,OSError):refused.append(name)
    else:raise AssertionError('Invalid CPU protocol accepted: '+name)


def fixture():
    # In-memory metadata only: no plan file, real ELF, GPU array or launch claim.
    pins={name:'a'*64 for name in reader.STAGE}
    sizes={name:128 for name in reader.STAGE}
    pins['expected-parent.hsaco']=reader.base.IMAGE_HASHES['parent']
    pins['expected-candidate.hsaco']='b'*64
    sizes['expected-parent.hsaco']=2173616
    contract=dict(operator='q2-feature64',target='gfx1151',m=2560,logical_k=640,
        physical_k=768,tile_rows=48,borrowed_arguments=12,fixture_binary_sha256='a'*64,
        graph_geometry_by_arm=dict(parent=dict(grid=[20,657,1],threads=256),
                                   candidate=dict(grid=[40,657,1],threads=128)),
        images={role:dict(symbol=tag,display_name=tag,sha256=pins['expected-'+role+'.hsaco'],
                         bytes=sizes['expected-'+role+'.hsaco'])for role,tag in
                [('parent','RoutedQ2HalfStorageKernel'),('candidate','RoutedQ2Feature64Kernel')]})
    plan=dict(schema=reader.SCHEMA,cases=['fixture'],operator='q2-feature64',reference='native',
        fixture_argv=reader.base.ARGV,staged_sha256=pins,staged_sizes=sizes,numerical_contract=contract,
        future_grant=False,model_inference=False,quality_assessed=False,normal_default_changed=False)
    events,_=old.fixture()
    for row in events:
        if row.get('kernel_binding'):
            role='candidate'if row['arm']else'parent'
            row.update(name=contract['images'][role]['symbol'],**contract['graph_geometry_by_arm'][role])
    events.append(dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1))
    return plan,events


plan,events=fixture();contract=reader.check_contract(plan)
result=reader.check_events(events,contract)
assert result['graph_dependency_edges']==1
assert result['argument_binding']['arguments_per_function']==12
assert not any(key in result for key in ('passed','actual_GPU_launch_proven','operator_performance_assessed'))
reject('legacy_reader_refuses_private_geometry',lambda:reader.base.log_check(events[:-1],contract))
legacy=copy.deepcopy(events[:-1]);private=next(row for row in legacy if row.get('kernel_binding')and row['arm']==1)
private.update(grid=[20,657,1],threads=256)
reader.base.log_check(legacy,contract)
reject('private_reader_refuses_both_native',lambda:reader.check_events(legacy+[events[-1]],contract))

for key,value in [('schema','other'),('operator','q2-grid4'),('reference','candidate'),('cases',[]),
        ('fixture_argv',[]),('future_grant',True),('model_inference',True),
        ('quality_assessed',True),('normal_default_changed',True)]:
    bad=copy.deepcopy(plan);bad[key]=value
    reject('plan_'+key,lambda:reader.check_contract(bad))
for key,value in [('m',2559),('logical_k',768),('physical_k',640),('tile_rows',32),
                   ('borrowed_arguments',13),('target','gfx1100'),('m',2560.0)]:
    bad=copy.deepcopy(plan);bad['numerical_contract'][key]=value
    reject('contract_'+key+'_'+str(value),lambda:reader.check_contract(bad))
for role in ('parent','candidate'):
    for key,value in [('grid',[20,657,1]if role=='candidate'else[40,657,1]),
            ('grid',[40 if role=='candidate'else 20,657,True]),
            ('threads',256 if role=='candidate'else 128),('threads',128.0 if role=='candidate'else 256.0)]:
        bad=copy.deepcopy(plan);bad['numerical_contract']['graph_geometry_by_arm'][role][key]=value
        reject('contract_geometry_'+role+'_'+key+'_'+str(value),lambda:reader.check_contract(bad))
    for key,value in [('display_name','WrongKernel'),('symbol',''),('sha256','c'*64),('bytes',0)]:
        bad=copy.deepcopy(plan);bad['numerical_contract']['images'][role][key]=value
        reject('contract_image_'+role+'_'+key,lambda:reader.check_contract(bad))

for arm in (0,1):
    for key,value in [('name','WrongKernel'),('grid',[10,657,1]),('grid',[80,657,1]),
                      ('grid',[20,658,1]),('grid',[20,657,True]),
                      ('threads',128 if arm==0 else 256),('threads',256.0),
                      ('threads',False),('arm',bool(arm))]:
        bad=copy.deepcopy(events)
        row=next(row for row in bad if row.get('kernel_binding')and row['arm']==arm);row[key]=value
        reject('event_geometry_'+str(arm)+'_'+key+'_'+str(value),lambda:reader.check_events(bad,contract))
    # Same total threads as the legal arm, still a wrong feature ownership.
    bad=copy.deepcopy(events);row=next(row for row in bad if row.get('kernel_binding')and row['arm']==arm)
    row.update(grid=[10 if arm==0 else 20,657,1],threads=512 if arm==0 else 256)
    reject('same_total_threads_wrong_shape_'+str(arm),lambda:reader.check_events(bad,contract))
for key,value in [('dependency_binding',False),('from_arm',1),('to_arm',0),('edges',0)]:
    bad=copy.deepcopy(events);bad[-1][key]=value
    reject('edge_'+key,lambda:reader.check_events(bad,contract))
reject('missing_edge',lambda:reader.check_events(events[:-1],contract))
reject('duplicate_edge',lambda:reader.check_events(events+[events[-1]],contract))
bad=copy.deepcopy(events);next(row for row in bad if row.get('argument_binding'))['actual'].pop()
reject('missing_borrowed_argument',lambda:reader.check_events(bad,contract))
bad=copy.deepcopy(events);bad[0]['required_stores']=False
reject('required_store_check_kept',lambda:reader.check_events(bad,contract))
bad=copy.deepcopy(events);next(row for row in bad if row.get('timing'))['candidate_ms']=float('nan')
reject('nonfinite_timing_check_kept',lambda:reader.check_events(bad,contract))

with tempfile.TemporaryDirectory(prefix='q2-feature64-empty-evidence-')as temp:
    child=subprocess.run([sys.executable,'-B',str(HERE/'review-q2-feature64.py'),temp,'a'*64],
                         capture_output=True,text=True,timeout=30)
    assert child.returncode==1
    refusal=json.loads((Path(temp)/'independent-review.json').read_bytes())
    assert refusal['passed']is False and refusal['actual_GPU_launch_proven']is False
    assert refusal['operator_performance_assessed']is False

print(json.dumps(dict(passed=True,CPU_only=True,new_GPU_work=False,negative_controls=len(refused),
    inherited_full_array_FP64_argument_timing_refusals=len(old.refused),
    original_native_geometry_still_required=True,actual_empty_evidence_CLI_exit=child.returncode,
    actual_GPU_qualification=False,performance_measured=False,refusals=refused)))
