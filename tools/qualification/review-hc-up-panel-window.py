# SPDX-License-Identifier: MIT
"""Sealed HC panel window: saved full arrays and all three actual loaded images."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def array_review(root):
    spec=importlib.util.spec_from_file_location('hc_panel_saved_arrays',root/'review-hc-up-panel.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    return reader.check(root)
def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']=='synapse-lie.hc-up-panel-window.v1' and p['cases']==['panel-up']
    assert len(p['component_specs'])==1
    s=p['component_specs'][0]
    assert s['case']==s['directory']=='panel-up' and type(s['comparison_id']) is int and s['comparison_id']==1
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    r=root/s['directory'];assert sha(r/'plan.json')==s['plan_sha256']
    child=json.loads((r/'plan.json').read_bytes())
    assert child['schema']=='synapse-lie.hc-up-panel-component.v1' and child['variant_pair']==[0,1]
    assert child['function_symbols']==s['function_symbols'] and child['operation_contract']==p['operation_contract']
    assert child['loaded_images']==p['loaded_images']
    for name,digest in child['staged_sha256'].items():assert sha(r/name)==digest,name
    ex=json.loads((r/'fixture-exit.json').read_bytes())
    assert type(ex['actual_exit_code']) is int and ex['actual_exit_code']==0 and ex['timed_out'] is False
    assert ex['argv']==p['fixture_argv']
    q=array_review(r)
    expected=dict(passed=True,model_inference=False,quality_assessed=False,model_performance_claim=False,
        raw_pack_alignments=8,raw_pack_original_elements=26214400,numerical_records=35,
        full_array_pairs=121,original_panel_permutations=43,FP64_witnesses=560,
        changed_input_graph_replays=6,graphs=38,timing_pairs=48,measured_pairs=36)
    for key,value in expected.items():
        assert json.dumps(q[key])==json.dumps(value),key
    assert len(q['performance'])==6
    images=r/'loaded-images';capture=json.loads((images/'loaded-codeobjects.json').read_bytes())
    assert capture['passed'] is True and [x['name'] for x in capture['targets']]==['parent','candidate','carry']
    for role in ('parent','candidate','carry'):
        expected_image=images/('expected-'+role+'.hsaco');loaded=images/('loaded-'+role+'-storage.hsaco')
        pin=child['loaded_images'][role];row=next(x for x in capture['targets'] if x['name']==role)
        assert sha(expected_image)==sha(loaded)==pin['sha256']
        assert expected_image.stat().st_size==loaded.stat().st_size==pin['bytes']
        assert row['expected_prefix_bytes']==row['loaded_storage_bytes']==pin['bytes']
    return dict(passed=True,plan_sha256=want,component=q,all_three_complete_loaded_images_exact=True,
        raw_archive=dict(path=str(r/'arrays.bin.gz'),sha256=sha(r/'arrays.bin.gz'),bytes=(r/'arrays.bin.gz').stat().st_size),
        model_inference=False,quality_assessed=False,model_performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
    raise SystemExit(0 if out['passed'] else 1)
