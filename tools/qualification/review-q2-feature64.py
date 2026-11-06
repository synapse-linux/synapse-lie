# SPDX-License-Identifier: MIT
"""Four-wave Q2 launch contract; unchanged complete encoded-array/FP64 reader."""
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('feature64_complete_q2_reader',HERE/'review-q2-code-reuse.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SCHEMA='synapse-lie.q2-feature64-component.v1'
GEOMETRIES=((20,657,1,256),(40,657,1,128))
STAGE={'fixture','review-q2-feature64.py','review-q2-code-reuse.py','q2-array-oracle.py',
       'review-attention-mask-union-run.py','expected-parent.hsaco','expected-candidate.hsaco'}


def check_contract(p):
    assert p['schema']==SCHEMA and p['cases']==['fixture']and p['operator']=='q2-feature64'
    assert p['reference']=='native'and p['fixture_argv']==base.ARGV
    assert set(p['staged_sha256'])==set(p['staged_sizes'])==STAGE
    assert p['future_grant']is False and p['model_inference']is False
    assert p['quality_assessed']is False and p['normal_default_changed']is False
    for name in STAGE:
        assert type(p['staged_sha256'][name])is str and re.fullmatch('[0-9a-f]{64}',p['staged_sha256'][name])
        base.io.integer(p['staged_sizes'][name],1,64*1024**2)
    c=p['numerical_contract']
    assert c['operator']=='q2-feature64'and c['target']=='gfx1151'
    for key,want in [('m',2560),('logical_k',640),('physical_k',768),('tile_rows',48),('borrowed_arguments',12)]:
        assert type(c[key])is int and c[key]==want
    assert c['fixture_binary_sha256']==p['staged_sha256']['fixture']
    assert set(c['images'])==set(c['graph_geometry_by_arm'])=={'parent','candidate'}
    for arm,(role,tag)in enumerate([('parent','RoutedQ2HalfStorageKernel'),('candidate','RoutedQ2Feature64Kernel')]):
        pin=c['images'][role];geometry=c['graph_geometry_by_arm'][role]
        assert type(pin['display_name'])is str and tag in pin['display_name']
        assert type(pin['symbol'])is str and pin['symbol']
        assert pin['sha256']==p['staged_sha256']['expected-'+role+'.hsaco']
        assert pin['bytes']==p['staged_sizes']['expected-'+role+'.hsaco']
        assert type(pin['bytes'])is int
        base.io.exact_record(geometry,dict(grid=list(GEOMETRIES[arm][:3]),threads=GEOMETRIES[arm][3]))
        assert type(geometry['grid'])is list and all(type(v)is int for v in geometry['grid'])
        assert type(geometry['threads'])is int
    assert c['images']['parent']['sha256']==base.IMAGE_HASHES['parent']
    assert c['images']['parent']['bytes']==2173616
    assert c['images']['candidate']['sha256']!=c['images']['parent']['sha256']
    return c


def check_events(events,c):
    assert len(events)==58
    edges=[row for row in events if 'dependency_binding'in row]
    assert len(edges)==1
    base.io.exact_record(edges[0],dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1))
    filtered=[row for row in events if 'dependency_binding'not in row]
    result=base.log_check(filtered,c,kernel_geometries=GEOMETRIES)
    result.update(graph_dependency_edges=1,geometry_contract_by_arm=c['graph_geometry_by_arm'])
    return result


def check(root,want):
    root=Path(root);assert type(want)is str and re.fullmatch('[0-9a-f]{64}',want)
    assert base.io.digest(root/'plan.json')==want
    p=base.io.json_file(root,'plan.json');c=check_contract(p)
    for name,digest in p['staged_sha256'].items():
        file=base.io.plain(root,name,64*1024**2)
        assert base.io.digest(file)==digest and file.stat().st_size==p['staged_sizes'][name]
    base.io.exact_record(base.io.json_file(root,'fixture-exit.json'),
        dict(actual_exit_code=0,timed_out=False,argv=base.ARGV))
    assert base.io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[base.io.decode(row)for row in base.io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    logs=check_events(events,c)
    images=base.loaded_check(root,c,image_hashes={role:c['images'][role]['sha256']for role in ['parent','candidate']})
    arrays=base.archive_check(root)
    return dict(passed=True,plan_sha256=want,operator='q2-feature64',reference='native',
        **logs,**arrays,images=images,actual_GPU_launch_proven=True,full_loaded_storage_exact=True,
        exact_bits=True,model_inference=False,quality_assessed=False,
        model_performance_assessed=False,operator_performance_assessed=True,
        normal_default_changed=False,future_grant=False)


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: review-q2-feature64.py ROOT PLAN_SHA256')
    root=Path(sys.argv[1]);result=dict(passed=False,actual_GPU_launch_proven=False,
        model_inference=False,quality_assessed=False,operator_performance_assessed=False)
    try:result.update(check(root,sys.argv[2]))
    except Exception as error:result['error']=repr(error)
    with(root/'independent-review.json').open('x')as output:json.dump(result,output,indent=2);output.write('\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'),
                         operator_performance_assessed=result['operator_performance_assessed'])))
    raise SystemExit(0 if result['passed']else 1)
