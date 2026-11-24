# SPDX-License-Identifier: MIT
"""Reuse unchanged full-array/FP64 checks; validate dynamic descriptor contents."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reuse4_typed_grid_reader',HERE/'review-q2-grid4.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
base=parent.base
SCHEMA='synapse-lie.q2-reuse4-component.v1'
STAGE=parent.STAGE|{'review-q2-reuse4.py'}

def check_contract(p):
    assert p['schema']==SCHEMA and p['cases']==['fixture'] and p['operator']=='q2-reuse4'
    assert p['reference']=='native' and p['fixture_argv']==base.ARGV
    assert set(p['staged_sha256'])==set(p['staged_sizes'])==STAGE
    assert p['future_grant']is False and p['model_inference']is False
    assert p['quality_assessed']is False and p['normal_default_changed']is False
    c=p['numerical_contract']
    assert c['operator']=='q2-reuse4' and c['target']=='gfx1151'
    assert (c['m'],c['logical_k'],c['physical_k'],c['tile_rows'],c['threads'])==(2560,640,768,48,256)
    assert c['graph_grid']==[20,657,1] and c['fixture_binary_sha256']==p['staged_sha256']['fixture']
    assert c['original_argument_prefix']==12 and c['candidate_arguments']==13
    assert c['candidate_descriptor_argument']==dict(index=12,bytes=4,offset=96,kernarg_bytes=100)
    assert set(c['images'])=={'parent','candidate'}
    for role,tag in [('parent','RoutedQ2HalfStorageKernel'),('candidate','RoutedQ2Reuse4Kernel')]:
        pin=c['images'][role]
        assert tag in pin['display_name'] and pin['symbol']
        assert pin['sha256']==p['staged_sha256']['expected-'+role+'.hsaco']
        assert pin['bytes']==p['staged_sizes']['expected-'+role+'.hsaco']
    return c

def routing_check(events):
    rows=[(i,r)for i,r in enumerate(events)if 'routing_binding'in r]
    assert len(rows)==3
    bands=[0,1,15,17,33,49,97]
    original=[e|(t<<16)for e in range(512)for t in range(((bands[e%7]+15)//16*16+47)//48)]
    assert len(original)==657
    orders=[original,sorted(original,key=lambda x:(x>>16,x&65535)),list(reversed(original))]
    groups=[]
    for n,((at,r),want)in enumerate(zip(rows,orders,strict=True)):
        base.io.exact_record(r,{'routing_binding':True,'pass':n,'case':17+n,'tiles':want})
        assert events[at+1]['case']==17+n and events[at+1]['graph']is True
        duplicate_groups=0
        for begin in range(0,len(want),4):
            experts=[value&65535 for value in want[begin:begin+4]]
            duplicate_groups+=len(set(experts))<len(experts)
        groups.append(dict(pass_index=n,descriptors=len(want),reused_expert_groups=duplicate_groups,
            native_groups=(len(want)+3)//4-duplicate_groups))
    assert len({tuple(x)for x in orders})==3
    assert groups[0]['reused_expert_groups']>0 and groups[1]['reused_expert_groups']==0
    return groups

def check_events(events,c):
    assert len(events)==62
    groups=routing_check(events)
    checked=parent.check_events([r for r in events if 'routing_binding'not in r],c)
    checked.update(changed_descriptor_graph_replays=3,descriptor_graph_groups=groups,
        same_descriptor_multiset_and_addresses=True)
    return checked

def check(root,want):
    root=Path(root);assert base.io.digest(root/'plan.json')==want
    p=base.io.json_file(root,'plan.json');c=check_contract(p)
    for name,digest in p['staged_sha256'].items():
        file=base.io.plain(root,name,64*1024**2)
        assert base.io.digest(file)==digest and file.stat().st_size==p['staged_sizes'][name]
    base.io.exact_record(base.io.json_file(root,'fixture-exit.json'),
        dict(actual_exit_code=0,timed_out=False,argv=base.ARGV))
    assert base.io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[base.io.decode(x)for x in base.io.plain(root,'fixture.stdout.jsonl',1024**2).read_bytes().splitlines()]
    logs=check_events(events,c)
    images=base.loaded_check(root,c,image_hashes={r:c['images'][r]['sha256']for r in ['parent','candidate']})
    arrays=base.archive_check(root)
    return dict(passed=True,plan_sha256=want,operator='q2-reuse4',reference='native',
        **logs,**arrays,images=images,actual_GPU_launch_proven=True,full_loaded_storage_exact=True,
        exact_bits=True,model_inference=False,quality_assessed=False,
        model_performance_assessed=False,operator_performance_assessed=True,
        normal_default_changed=False,future_grant=False)
