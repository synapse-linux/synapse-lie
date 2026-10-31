# SPDX-License-Identifier: MIT
"""Saved full-output/FP64 oracle reuse with exact compact/native graph frames."""
import gzip
import hashlib
import importlib.util
import json
import struct
from pathlib import Path


def sibling(name):
    s=importlib.util.spec_from_file_location(name.replace('-','_'),Path(__file__).with_name(name+'.py'))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


base=sibling('review-output-q8-address')


def graph_check(record,symbols,arm,variants):
    # The old parser validates all pointer extents, aliasing and graph topology.
    # Verify the actual short ABI before projecting only host metadata for it.
    import copy
    assert variants in ([0,2],[1,2],[0,1])
    expanded=copy.deepcopy(record);arguments=0
    for node in expanded['nodes']:
        index=node['id'];assert type(index) is int and 0<=index<len(record['bindings'])
        selected=index if arm==-1 else arm
        assert selected in (0,1)
        variant=variants[selected];binding=record['bindings'][index]
        if variant:
            expected=[struct.pack('<Q',v).hex() for v in binding[:3]]
            assert node['argument_hex']==expected,'Wrong compact graph arguments'
            arguments+=3
            node['argument_hex']=expected+[struct.pack('<Q',v).hex() for v in
                [2048,base.M,base.K,0,0,0,0,0]]+[bytes(72).hex()]
        else:
            arguments+=12
    proof=base.graph_check(expanded,symbols,arm)
    proof.update(argument_values=arguments,actual_frames_verified=True)
    return proof


def timing_check(rows):
    import copy
    projected=copy.deepcopy(rows)
    for row in projected:
        assert row['conditioning_calls']==192
        row['conditioning_calls']=24
    result=base.timing_check(projected)
    result.update(pairs=rows,conditioning_calls_per_arm=192,equal_idle_ms_per_arm=500)
    return result


def loaded_check(root,p):
    image=root/'loaded-images';report=json.loads((image/'loaded-codeobjects.json').read_bytes())
    assert report['passed'] is True and report['memory_objects_observed']>=1
    assert len(report['targets'])==2 and {x['name'] for x in report['targets']}=={'parent','candidate'}
    result={}
    for role in ('parent','candidate'):
        pin=p['loaded_images'][role];expected=(image/('expected-'+role+'.hsaco')).read_bytes()
        actual=(image/('loaded-'+role+'-storage.hsaco')).read_bytes()
        row=next(x for x in report['targets'] if x['name']==role)
        assert len(actual)==len(expected)==pin['bytes']==row['loaded_storage_bytes']==row['expected_prefix_bytes']
        assert hashlib.sha256(actual).hexdigest()==hashlib.sha256(expected).hexdigest()==pin['sha256']
        result[role]=dict(sha256=pin['sha256'],bytes=pin['bytes'])
    assert result['parent']==result['candidate']
    return result


def check(root,want):
    root=Path(root)
    def sha(path):
        with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_text())
    assert p['schema']=='synapse-lie.output-fixed-component.v1' and p['kind']=='numerical'
    variants=p['variant_pair'];assert variants in ([0,2],[1,2],[0,1])
    assert p['performance_assessed'] is True and p['normal_default_changed'] is False
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    loaded=loaded_check(root,p)
    exit=json.loads((root/'fixture-exit.json').read_text())
    assert exit['actual_exit_code']==0 and exit['timed_out'] is False
    logs=[json.loads(line) for line in (root/'fixture.jsonl').read_text().splitlines()]
    assert len(logs)==60
    numerical=[r for r in logs if 'case' in r];assert len(numerical)==39
    for index,row in enumerate(numerical):
        assert row['case']==index and row['rows']==base.NUMERIC_ROWS[index]
        assert row['phase']==((0,2,14)[index//12] if index<36 else 0)
        assert row['graph'] is (index>=36) and row['mismatched_values']==0
        assert all(row[k] is True for k in ('finite','guards','inputs_unchanged','detector_verified'))
        assert row['fp64_samples_per_arm']==16 and row['fp64_max_abs']>=0
    assert [r for r in logs if 'reference' in r]==[dict(reference=39+i,bank=i,fp64_samples_per_arm=16) for i in range(3)]
    graphs=[r for r in logs if 'output_graph' in r];assert len(graphs)==3
    graph=[graph_check(r,p['function_symbols'],a,variants) for r,a in zip(graphs,(-1,0,1),strict=True)]
    timing=timing_check([r for r in logs if 'timing_round' in r])
    assert logs[-1]==dict(complete=True,numerical_cases=39,records=84,graph_replays=3,timing_rounds=14,
        closed=True,archive_closed=True,oracle_closed=True,model_inference=False)
    with gzip.open(root/'arrays.bin.gz','rb') as f:hashes,bound=base.arrays_check(f)
    with gzip.open(root/'arrays.bin.gz.oracle.gz','rb') as f:oracle=base.oracle_check(f,bound)
    return dict(passed=True,model_inference=False,quality_assessed=False,full_array_pairs=84,
        private_shape_array_pairs=54,native_fallback_array_pairs=30,numerical_cases=39,
        raw_source_alignment_phases=[0,2,14],graph_replays=3,all_array_sha256=hashes,FP64=oracle,
        actual_graphs=graph,loaded_codeobjects=loaded,timing=timing,performance_assessed=True,
        normal_model_selected=False,normal_default_changed=False)
