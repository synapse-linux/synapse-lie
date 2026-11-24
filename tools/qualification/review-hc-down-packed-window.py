# SPDX-License-Identifier: MIT
"""Both complete packed HC comparisons, actual graph grids and loaded images."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(root,want):
    root=Path(root)
    assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']=='synapse-lie.hc-down-packed-window.v1'
    assert p['cases']==['native-wide','matched-wide'] and len(p['component_specs'])==2
    for name,digest in p['staged_sha256'].items():
        assert sha(root/name)==digest,name
    comparisons=[]
    for ref,s in enumerate(p['component_specs']):
        assert s['case']==s['directory']==p['cases'][ref] and s['comparison_id']==ref+1
        r=root/s['directory']
        assert sha(r/'plan.json')==s['plan_sha256']
        child=json.loads((r/'plan.json').read_bytes())
        assert child['schema']=='synapse-lie.hc-down-packed-component.v1'
        assert child['variant_pair']==[ref,2] and child['function_symbols']==s['function_symbols']
        for name,digest in child['staged_sha256'].items():
            assert sha(r/name)==digest,name
        ex=json.loads((r/'fixture-exit.json').read_bytes())
        assert ex['actual_exit_code']==0 and ex['timed_out'] is False
        spec=importlib.util.spec_from_file_location('hc_packed_saved_'+str(ref),r/'review-hc-down-packed.py')
        reader=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        q=reader.check(r,s['plan_sha256'])
        assert q['graph']['explicit_arguments']==32 and q['graph']['kernel_nodes']==8
        assert q['changed_graph_inputs_checked'] and q['timed_complete_arrays']==168
        images=r/'loaded-images'
        capture=json.loads((images/'loaded-codeobjects.json').read_bytes())
        assert capture['passed'] and [x['name'] for x in capture['targets']]==['parent','candidate']
        for role in ('parent','candidate'):
            expected=images/('expected-'+role+'.hsaco')
            loaded=images/('loaded-'+role+'-storage.hsaco')
            pin=child['loaded_images'][role]
            assert sha(expected)==sha(loaded)==pin['sha256']
            assert expected.stat().st_size==loaded.stat().st_size==pin['bytes']
            row=next(x for x in capture['targets'] if x['name']==role)
            assert row['expected_prefix_bytes']==row['loaded_storage_bytes']==pin['bytes']
        comparisons.append(dict(case=s['case'],component=q,
            raw_archive=dict(path=str(r/'arrays.bin.gz'),sha256=sha(r/'arrays.bin.gz'),bytes=(r/'arrays.bin.gz').stat().st_size)))
    return dict(passed=True,plan_sha256=want,comparisons=comparisons,
        complete_array_pairs=240,explicit_selected_shape_array_pairs=208,
        separately_labelled_native_fallback_array_pairs=32,fp64_witnesses=432,
        timed_complete_arrays=336,actual_native_matched_and_wide_module_bound=True,
        fallback_module_runtime_capture_claimed=False,model_inference=False,
        quality_assessed=False,model_performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)


if __name__=='__main__':
    root=Path(sys.argv[1])
    want=sys.argv[2]
    out=dict(passed=False,plan_sha256=want)
    try:
        out.update(check(root,want))
    except BaseException as error:
        out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
    raise SystemExit(0 if out['passed'] else 1)
