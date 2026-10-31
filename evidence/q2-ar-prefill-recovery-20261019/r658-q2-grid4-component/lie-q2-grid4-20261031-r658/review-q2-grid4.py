# SPDX-License-Identifier: MIT
"""Private typed-grid boundary over the unchanged complete Q2 array oracle."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grid4_complete_encoded_q2',HERE/'review-q2-code-reuse.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SCHEMA='synapse-lie.q2-grid4-component.v1'
STAGE={'fixture','review-q2-grid4.py','review-q2-code-reuse.py','q2-array-oracle.py',
       'review-attention-mask-union-run.py','expected-parent.hsaco','expected-candidate.hsaco'}

def check_contract(p):
    assert p['schema']==SCHEMA and p['cases']==['fixture'] and p['operator']=='q2-grid4'
    assert p['reference']=='native' and p['fixture_argv']==base.ARGV
    assert set(p['staged_sha256'])==set(p['staged_sizes'])==STAGE
    assert p['future_grant']is False and p['model_inference']is False
    assert p['quality_assessed']is False and p['normal_default_changed']is False
    c=p['numerical_contract']
    assert c['operator']=='q2-grid4' and c['target']=='gfx1151'
    assert (c['m'],c['logical_k'],c['physical_k'],c['tile_rows'],c['threads'])==(2560,640,768,48,256)
    assert c['graph_grid']==[20,657,1] and c['fixture_binary_sha256']==p['staged_sha256']['fixture']
    assert c['original_argument_prefix']==12 and c['candidate_arguments']==13
    assert c['candidate_descriptor_argument']==dict(index=12,bytes=4,offset=96,kernarg_bytes=100)
    assert set(c['images'])=={'parent','candidate'}
    for role,tag in [('parent','RoutedQ2HalfStorageKernel'),('candidate','RoutedQ2Grid4Kernel')]:
        pin=c['images'][role]
        assert tag in pin['display_name'] and pin['symbol']
        assert pin['sha256']==p['staged_sha256']['expected-'+role+'.hsaco']
        assert pin['bytes']==p['staged_sizes']['expected-'+role+'.hsaco']
    return c

def check_events(events,c):
    assert len(events)==59
    extras=[x for x in events if 'grid_count_binding' in x]
    assert len(extras)==1
    base.io.exact_record(extras[0],dict(grid_count_binding=True,argument=12,bytes=4,actual=657,expected=657))
    edges=[x for x in events if 'dependency_binding' in x]
    assert len(edges)==1
    base.io.exact_record(edges[0],dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1))
    filtered=[x for x in events if 'grid_count_binding'not in x and 'dependency_binding'not in x]
    result=base.log_check(filtered,c)
    result.update(graph_dependency_edges=1,explicit_descriptor_count_verified=True,
        candidate_argument_count=13,candidate_private_kernarg_bytes=100)
    return result

def check(root,want):
    root=Path(root);assert base.io.digest(root/'plan.json')==want
    p=base.io.json_file(root,'plan.json');c=check_contract(p)
    for name,digest in p['staged_sha256'].items():
        file=base.io.plain(root,name,64*1024**2)
        assert base.io.digest(file)==digest and file.stat().st_size==p['staged_sizes'][name]
    base.io.exact_record(base.io.json_file(root,'fixture-exit.json'),
        dict(actual_exit_code=0,timed_out=False,argv=base.ARGV))
    assert base.io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[base.io.decode(x) for x in base.io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    logs=check_events(events,c)
    images=base.loaded_check(root,c,image_hashes={r:c['images'][r]['sha256']for r in ['parent','candidate']})
    arrays=base.archive_check(root)
    return dict(passed=True,plan_sha256=want,operator='q2-grid4',reference='native',
        **logs,**arrays,images=images,actual_GPU_launch_proven=True,full_loaded_storage_exact=True,
        exact_bits=True,model_inference=False,quality_assessed=False,
        model_performance_assessed=False,operator_performance_assessed=True,
        normal_default_changed=False,future_grant=False)
