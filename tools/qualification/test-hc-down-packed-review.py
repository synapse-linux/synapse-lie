# SPDX-License-Identifier: MIT
"""Exercise the real inner schema/array reader and reject graph/protocol faults."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

HERE=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def run(reader):
    r=module('hc_packed_review_tested',reader)
    shared=module('hc_packed_saved_fixture',HERE/'test-hc-down-fixed-surface-review.py')
    legacy=module('hc_packed_original_numeric',HERE/'review-hc-down-chain.py')
    names=('_ZN3lie8qwen_hip7hc_downparent','_ZN3lie8qwen_hip7hc_downbuffer')
    logs=shared.logs_fixture()
    for row in logs:
        if 'graph_node' in row:
            row['symbol']=names[row['arm']]
            if row['arm']==0:row['arguments']=row['arguments'][:3]+[row['arguments'][8]]
            else:row['grid'][1]=32
    logs.insert(-1,dict(conditioning=True,idle_ms_per_arm=500,graph_replays_per_arm=64,
        complete_calls_per_arm=192,excluded_from_events=True))
    refused=0
    def reject(fn):
        nonlocal refused
        try:fn()
        except (AssertionError,KeyError,ValueError,TypeError,OSError,EOFError):refused+=1
        else:raise AssertionError('Invalid HC buffer evidence was accepted')
    assert r.graph_check(logs,names)['explicit_arguments']==32
    for i,row in enumerate(logs):
        if 'graph_node' in row:
            for arg in range(4):
                bad=copy.deepcopy(logs);bad[i]['arguments'][arg]^=1
                reject(lambda:r.graph_check(bad,names))
            for key,value in (('symbol','wrong'),('arm',2),('grid',[5,63,1]),
                              ('block',[128,1,1]),('dynamic_lds',4),('arguments',row['arguments']+[0])):
                bad=copy.deepcopy(logs);bad[i][key]=value;reject(lambda:r.graph_check(bad,names))
        if 'graph_edge' in row:
            bad=copy.deepcopy(logs);bad[i]['to']=bad[i]['from'];reject(lambda:r.graph_check(bad,names))
    for key in ('graph_node','graph_bank','graph_edge'):
        bad=copy.deepcopy(logs);bad.pop(next(i for i,x in enumerate(bad) if key in x))
        reject(lambda:r.graph_check(bad,names))
    with tempfile.TemporaryDirectory(prefix='lie-hc-buffer-reader-',dir=HERE.parents[1]/'build') as temporary:
        root=Path(temporary)
        shared.shared.write_full_fixture(root,r.ROWS)
        plan=dict(schema=r.SCHEMA,cases=['fixture'],performance_assessed=True,
            array_encoding='hc-chain-typed-v1',axis=r.AXES[0],
            variant_pair=[0,2],function_symbols=dict(parent=names[0],candidate=names[1]))
        raw=json.dumps(plan).encode();(root/'plan.json').write_bytes(raw)
        digest=hashlib.sha256(raw).hexdigest()
        (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
        def save(rows):(root/'fixture.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
        save(logs);result=r.check(root,digest)
        assert result['private_candidate_array_pairs']==104 and result['native_fallback_array_pairs']==16
        assert result['fp64_witnesses']==216 and result['negative_controls']==36
        # Exercise the second actual plan role too, with the same full arrays.
        plan['axis']=r.AXES[1];plan['variant_pair']=[1,2]
        raw=json.dumps(plan).encode();(root/'plan.json').write_bytes(raw)
        digest=hashlib.sha256(raw).hexdigest()
        assert r.check(root,digest)['variant_pair']==[1,2]
        # Reproduce the old classifier refusal, then consume the real encoded
        # full-array fixture with the corrected schema, not a mocked check().
        reject(lambda:legacy.check(root,digest,schema=r.SCHEMA,parent_kernels=1,
            graph_validator=lambda rows:r.graph_check(rows,names)))
        reject(lambda:r.check(root,'0'*64))
        for key,value in (('idle_ms_per_arm',0),('graph_replays_per_arm',63),
                          ('complete_calls_per_arm',191),('excluded_from_events',False)):
            bad=copy.deepcopy(logs);next(x for x in bad if 'conditioning' in x)[key]=value
            save(bad);reject(lambda:r.check(root,digest))
        save([x for x in logs if 'conditioning' not in x]);reject(lambda:r.check(root,digest));save(logs)
        (root/'fixture-exit.json').write_text('{"actual_exit_code":1}')
        reject(lambda:r.check(root,digest))
        (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
        with (root/'arrays.bin.gz').open('ab') as stream:stream.write(b'invalid-tail')
        reject(lambda:r.check(root,digest))
    return dict(passed=True,GPU_used=False,real_inner_reader_exercised=True,
        full_CPU_reader_array_pairs=120,FP64_witnesses=216,deliberate_array_faults=36,
        invalid_graph_or_protocol_controls=refused,old_schema_omission_reproduced=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reader',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run(args.reader)))
