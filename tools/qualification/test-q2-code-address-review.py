# SPDX-License-Identifier: MIT
"""CPU refusal controls only; fabricated records are never GPU qualification."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    out=importlib.util.module_from_spec(spec);spec.loader.exec_module(out);return out
captured=io.StringIO()
with contextlib.redirect_stdout(captured):
    historical=module('complete_q2_oracle_CPU_controls',HERE/'test-q2-code-reuse-review.py')
reader=module('code_address_CPU_controls',HERE/'review-q2-code-address.py')
refused=[]
def reject(name,fn):
    try:fn()
    except (AssertionError,KeyError,ValueError,TypeError,OSError):refused.append(name)
    else:raise AssertionError('Invalid CPU record accepted: '+name)
for operator,reference,parent,candidate in [('q2-code-global32','native','RoutedQ2HalfStorageKernel','RoutedQ2CodeGlobal32Kernel'),
        ('q2-code-buffer128','global32','RoutedQ2CodeGlobal32Kernel','RoutedQ2CodeBuffer128Kernel')]:
    pins={n:'a'*64 for n in reader.STAGE};sizes={n:128 for n in reader.STAGE}
    plan=dict(schema=reader.SCHEMA,cases=['fixture'],fixture_argv=reader.base.ARGV,
        operator=operator,reference=reference,staged_sha256=pins,staged_sizes=sizes,
        future_grant=False,model_inference=False,quality_assessed=False,normal_default_changed=False,
        numerical_contract=dict(operator=operator,target='gfx1151',m=2560,logical_k=640,physical_k=768,
            tile_rows=48,threads=256,graph_grid=[20,657,1],fixture_binary_sha256='a'*64,
            images={role:dict(symbol=name,display_name=name,sha256='a'*64,bytes=128)
                    for role,name in [('parent',parent),('candidate',candidate)]}))
    assert reader.check_contract(plan)
    for key,value in [('schema','unknown'),('operator','q2-code-unknown'),('reference','wrong'),
            ('cases',[]),('fixture_argv',[]),('model_inference',True),('future_grant',True),
            ('normal_default_changed',True),('quality_assessed',True)]:
        bad=copy.deepcopy(plan);bad[key]=value
        reject(operator+'_'+key,lambda:reader.check_contract(bad))
    for key,value in [('m',2559),('logical_k',768),('physical_k',640),('tile_rows',32),
            ('threads',128),('graph_grid',[20,657,2])]:
        bad=copy.deepcopy(plan);bad['numerical_contract'][key]=value
        reject(operator+'_'+key,lambda:reader.check_contract(bad))
    for role in ('parent','candidate'):
        for key,value in [('display_name','WrongKernel'),('sha256','b'*64),('bytes',127)]:
            bad=copy.deepcopy(plan);bad['numerical_contract']['images'][role][key]=value
            reject(operator+'_'+role+'_'+key,lambda:reader.check_contract(bad))
events,contract=historical.fixture()
events.append(dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1))
assert reader.check_events(events,contract)['graph_dependency_edges']==1
for key,value in [('from_arm',1),('to_arm',0),('edges',0),('dependency_binding',False)]:
    bad=copy.deepcopy(events);bad[-1][key]=value
    reject('edge_'+key,lambda:reader.check_events(bad,contract))
reject('missing_edge',lambda:reader.check_events(events[:-1],contract))
reject('duplicate_edge',lambda:reader.check_events(events+[events[-1]],contract))
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=len(refused),
    inherited_complete_array_FP64_argument_timing_controls=len(historical.refused),
    actual_GPU_qualification=False,model_performance=False,refusals=refused)))
