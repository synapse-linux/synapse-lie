# SPDX-License-Identifier: MIT
"""CPU reader controls; fabricated events are never GPU execution evidence."""
import contextlib,copy,importlib.util,io,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
with contextlib.redirect_stdout(io.StringIO()):old=load('grid4_inherited_controls',HERE/'test-q2-code-reuse-review.py')
r=load('grid4_reader_controls',HERE/'review-q2-grid4.py');refused=[]
def reject(name,fn):
    try:fn()
    except(AssertionError,KeyError,ValueError,TypeError,OSError):refused.append(name)
    else:raise AssertionError('Invalid CPU evidence accepted: '+name)
pins={n:'a'*64 for n in r.STAGE};sizes={n:128 for n in r.STAGE}
p=dict(schema=r.SCHEMA,cases=['fixture'],fixture_argv=r.base.ARGV,operator='q2-grid4',reference='native',
    staged_sha256=pins,staged_sizes=sizes,future_grant=False,model_inference=False,
    quality_assessed=False,normal_default_changed=False,
    numerical_contract=dict(operator='q2-grid4',target='gfx1151',m=2560,logical_k=640,physical_k=768,
        tile_rows=48,threads=256,graph_grid=[20,657,1],fixture_binary_sha256='a'*64,
        original_argument_prefix=12,candidate_arguments=13,
        candidate_descriptor_argument=dict(index=12,bytes=4,offset=96,kernarg_bytes=100),
        images={role:dict(symbol=tag,display_name=tag,sha256='a'*64,bytes=128)
            for role,tag in [('parent','RoutedQ2HalfStorageKernel'),('candidate','RoutedQ2Grid4Kernel')]}))
assert r.check_contract(p)
for key,value in [('schema','wrong'),('operator','unknown'),('reference','other'),('cases',[]),
        ('fixture_argv',[]),('model_inference',True),('future_grant',True),('quality_assessed',True),('normal_default_changed',True)]:
    bad=copy.deepcopy(p);bad[key]=value;reject(key,lambda:r.check_contract(bad))
for key,value in [('m',2559),('logical_k',768),('physical_k',640),('tile_rows',32),('threads',128),
        ('graph_grid',[20,657,2]),('original_argument_prefix',11),('candidate_arguments',12)]:
    bad=copy.deepcopy(p);bad['numerical_contract'][key]=value;reject(key,lambda:r.check_contract(bad))
for key,value in [('index',11),('bytes',8),('offset',100),('kernarg_bytes',352)]:
    bad=copy.deepcopy(p);bad['numerical_contract']['candidate_descriptor_argument'][key]=value
    reject('typed_'+key,lambda:r.check_contract(bad))
for role in ['parent','candidate']:
    for key,value in [('display_name','WrongKernel'),('sha256','b'*64),('bytes',127)]:
        bad=copy.deepcopy(p);bad['numerical_contract']['images'][role][key]=value
        reject(role+'_'+key,lambda:r.check_contract(bad))
events,contract=old.fixture()
# The base fixture's terminal record must remain last.
events[-1:-1]=[dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1),
    dict(grid_count_binding=True,argument=12,bytes=4,actual=657,expected=657)]
assert r.check_events(events,contract)['explicit_descriptor_count_verified']
for key,value in [('grid_count_binding',False),('argument',11),('bytes',8),('actual',656),('expected',656),('actual',True)]:
    bad=copy.deepcopy(events);next(x for x in bad if 'grid_count_binding'in x)[key]=value
    reject('grid_'+key+str(value),lambda:r.check_events(bad,contract))
for key,value in [('from_arm',1),('to_arm',0),('edges',0),('dependency_binding',False)]:
    bad=copy.deepcopy(events);next(x for x in bad if 'dependency_binding'in x)[key]=value
    reject('edge_'+key,lambda:r.check_events(bad,contract))
for flag in ['grid_count_binding','dependency_binding']:
    reject('missing_'+flag,lambda flag=flag:r.check_events([x for x in events if flag not in x],contract))
    reject('duplicate_'+flag,lambda flag=flag:r.check_events(events+[next(x for x in events if flag in x)],contract))
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=len(refused),
    inherited_full_array_FP64_argument_timing_controls=len(old.refused),refusals=refused,
    actual_GPU_qualification=False)))
