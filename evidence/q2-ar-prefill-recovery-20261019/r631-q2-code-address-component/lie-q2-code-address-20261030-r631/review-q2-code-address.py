# SPDX-License-Identifier: MIT
"""Private transport boundary over the unchanged complete encoded-Q2 oracle."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('retained_encoded_q2_reader',HERE/'review-q2-code-reuse.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SCHEMA='synapse-lie.q2-code-address-component.v1'
STAGE={'fixture','review-q2-code-address.py','review-q2-code-reuse.py',
       'q2-array-oracle.py','review-attention-mask-union-run.py',
       'expected-parent.hsaco','expected-candidate.hsaco'}


def check_contract(plan):
    assert plan['schema']==SCHEMA and plan['cases']==['fixture']
    assert plan['fixture_argv']==base.ARGV
    assert plan['operator'] in ('q2-code-global32','q2-code-buffer128')
    assert plan['reference']==('native' if plan['operator']=='q2-code-global32' else 'global32')
    assert set(plan['staged_sha256'])==set(plan['staged_sizes'])==STAGE
    assert plan['future_grant']is False and plan['model_inference']is False
    assert plan['quality_assessed']is False and plan['normal_default_changed']is False
    c=plan['numerical_contract']
    assert c['operator']==plan['operator']and c['target']=='gfx1151'
    assert (c['m'],c['logical_k'],c['physical_k'],c['tile_rows'],c['threads'])==(2560,640,768,48,256)
    assert c['graph_grid']==[20,657,1]and c['fixture_binary_sha256']==plan['staged_sha256']['fixture']
    assert set(c['images'])=={'parent','candidate'}
    tags={'native':'RoutedQ2HalfStorageKernel','global32':'RoutedQ2CodeGlobal32Kernel',
          'buffer128':'RoutedQ2CodeBuffer128Kernel'}
    for role,kind in [('parent',plan['reference']),('candidate',plan['operator'].removeprefix('q2-code-'))]:
        pin=c['images'][role]
        assert tags[kind] in pin['display_name'] and pin['symbol']
        assert pin['sha256']==plan['staged_sha256']['expected-'+role+'.hsaco']
        assert pin['bytes']==plan['staged_sizes']['expected-'+role+'.hsaco']
    return c


def check_events(events,contract):
    assert len(events)==58
    edges=[r for r in events if 'dependency_binding'in r]
    assert len(edges)==1
    base.io.exact_record(edges[0],dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1))
    result=base.log_check([r for r in events if 'dependency_binding'not in r],contract)
    result['graph_dependency_edges']=1
    return result


def check(root,want):
    root=Path(root)
    assert base.io.digest(root/'plan.json')==want
    plan=base.io.json_file(root,'plan.json');contract=check_contract(plan)
    for name,digest in plan['staged_sha256'].items():
        path=base.io.plain(root,name,64*1024**2)
        assert base.io.digest(path)==digest and path.stat().st_size==plan['staged_sizes'][name]
    base.io.exact_record(base.io.json_file(root,'fixture-exit.json'),
        dict(actual_exit_code=0,timed_out=False,argv=base.ARGV))
    assert base.io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[base.io.decode(r)for r in base.io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    log=check_events(events,contract)
    pins={role:contract['images'][role]['sha256']for role in ('parent','candidate')}
    images=base.loaded_check(root,contract,image_hashes=pins)
    arrays=base.archive_check(root)
    return dict(passed=True,plan_sha256=want,operator=plan['operator'],reference=plan['reference'],
        **log,**arrays,images=images,actual_GPU_launch_proven=True,
        full_loaded_storage_exact=True,exact_bits=True,model_inference=False,quality_assessed=False,
        model_performance_assessed=False,operator_performance_assessed=True,
        normal_default_changed=False,future_grant=False)
