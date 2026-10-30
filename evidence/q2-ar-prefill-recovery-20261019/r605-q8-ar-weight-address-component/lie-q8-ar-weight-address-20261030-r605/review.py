# SPDX-License-Identifier: MIT
"""Exact saved raw bytes, arrays, FP64 witnesses, graph and timing review."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
def module(root,name):
    s=importlib.util.spec_from_file_location(name.replace('-','_'),root/(name+'.py'))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def check(root,want):
    root=Path(root);data=(root/'plan.json').read_bytes();assert hashlib.sha256(data).hexdigest()==want
    p=json.loads(data);assert p['schema']=='synapse-lie.q8-ar-weight-address-window.v1'
    assert p['cases']==['raw','numerical']and p['performance_assessed']is False
    for n,w in p['staged_sha256'].items():
        with(root/n).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==w,n
    for n in p['cases']:
        raw=(root/n/'plan.json').read_bytes()
        assert raw==(json.dumps(p['child_plans'][n],sort_keys=True,indent=2)+'\n').encode()
        assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256'][n]
        ex=json.loads((root/n/'fixture-exit.json').read_bytes())
        assert ex['actual_exit_code']==0 and ex['timed_out']is False
    numeric=module(root,'review-q8-k-row-pairs');raw_reader=module(root,'review-q8-ar-weight-raw')
    logs=[json.loads(x)for x in(root/'raw/fixture.jsonl').read_text().splitlines()]
    assert len(logs)==9
    for i,x in enumerate(logs[:-1]):
        assert x==dict(raw_case=i,m=16384 if i<4 else 13312,base_offset=(32,34,38,46)[i%4],packets=328000,integer_transport_only=True)
    assert logs[-1]==dict(raw_complete=True,cases=8,closed=True,archive_closed=True,model_inference=False)
    raw=raw_reader.check(root/'raw/arrays.bin.gz')
    raw['loaded_codeobjects']=numeric.loaded(root/'raw',p['child_plans']['raw'])
    q=numeric.check(root/'numerical',p['child_plan_sha256']['numerical'],component_schema='synapse-lie.q8-ar-weight-address-component.v1',candidate_threads=64,candidate_rows=1,conditioned=True)
    assert raw['cases']==8 and raw['integer_packets']==2624000 and raw['code_words']==5248000
    assert q['full_output_pairs']==103 and q['fp64_witnesses']==76
    assert q['graph_contract']['explicit_pointer_arguments']==42
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,original_Q8_bytes_exact=True,
        raw_byte_cases=8,full_array_pairs=103,encoded_FP64_witnesses=76,changed_input_graph_replays=3,
        case_results=dict(raw=raw,numerical=q),model_inference=False,model_performance_assessed=False,
        quality_assessed=False,performance_assessed=False,operator_performance_assessed=True,normal_default_changed=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
