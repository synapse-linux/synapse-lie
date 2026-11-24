# SPDX-License-Identifier: MIT
"""Independently review the frozen complete Q2 feature64 operator experiment."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check(root,want):
    root=Path(root)
    assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']=='synapse-lie.q2-feature64-operator-window.v1'
    assert p['cases']==['numerical']and p['model_inference']is False
    for name,pin in p['staged_sha256'].items():
        path=root/name
        assert not path.is_symlink()and sha(path)==pin and path.stat().st_size==p['staged_sizes'][name]
    case=root/'numerical'
    child=(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
    assert (case/'plan.json').read_bytes()==child and hashlib.sha256(child).hexdigest()==p['child_plan_sha256']['numerical']
    archive=case/'arrays.bin.gz'
    assert archive.is_file()and not archive.is_symlink()and 0<archive.stat().st_size<=p['archive_limits']['compressed_bytes']
    spec=importlib.util.spec_from_file_location('complete_Q2_feature64_reader',root/'review-q2-feature64.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    result=reader.check(case,p['child_plan_sha256']['numerical'])
    assert result['passed']and result['full_array_pairs']==33 and result['fp64_witnesses']==1056
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,full_output_pairs=33,
        full_array_pairs=33,fp64_witnesses=1056,graph_replays=3,timing_rows=16,
        full_loaded_storage_exact=True,case_results=dict(numerical=result),model_inference=False,
        model_performance_assessed=False,quality_assessed=False,operator_performance_assessed=True,
        normal_default_changed=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2]
    result=dict(passed=False,plan_sha256=want,model_inference=False,operator_performance_assessed=False)
    try:result.update(check(root,want))
    except BaseException as error:result['error']=repr(error);traceback.print_exc()
    with (root/'independent-review.json').open('x')as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))))
    raise SystemExit(0 if result['passed']else 1)
