# SPDX-License-Identifier: MIT
"""Frozen full SSM oracle plus actual complete-module/changed-input binding."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('ssm_arrays',Path(__file__).with_name('review-ssm-wave16.py'))
arrays=importlib.util.module_from_spec(spec)
spec.loader.exec_module(arrays)


def loaded_check(root,p):
    image=root/'loaded-images'
    report=json.loads((image/'loaded-codeobjects.json').read_text())
    assert report['passed'] is True and type(report['memory_objects_observed']) is int and report['memory_objects_observed']>=1
    assert len(report['targets'])==2 and {x['name']for x in report['targets']}=={'parent','candidate'}
    assert set(p['loaded_images'])=={'parent','candidate'}
    result={}
    for role in ('parent','candidate'):
        want=p['loaded_images'][role]
        expected=(image/('expected-'+role+'.hsaco')).read_bytes()
        actual=(image/('loaded-'+role+'-storage.hsaco')).read_bytes()
        entry=next(x for x in report['targets']if x['name']==role)
        assert len(expected)==want['bytes']==entry['expected_prefix_bytes'] and hashlib.sha256(expected).hexdigest()==want['sha256']
        assert len(expected)<=len(actual)==entry['loaded_storage_bytes']<=64*1024*1024 and actual[:len(expected)]==expected
        result[role]=dict(expected_sha256=want['sha256'],actual_storage_sha256=hashlib.sha256(actual).hexdigest(),actual_storage_bytes=len(actual))
    assert result['parent']['expected_sha256']==result['candidate']['expected_sha256']
    return result


def check(root,want,*,schema='synapse-lie.ssm-register-b-component.v1'):
    root=Path(root)
    raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw)
    assert schema in ('synapse-lie.ssm-register-b-component.v1','synapse-lie.ssm-b-striped-component.v1','synapse-lie.ssm-small-tile-component.v1','synapse-lie.ssm-scale-register-component.v1','synapse-lie.ssm-full-tokens-component.v1','synapse-lie.ssm-grid4-fixed-component.v1','synapse-lie.ssm-k32-loop-component.v1','synapse-lie.ssm-b-lookahead-component.v1','synapse-lie.ssm-grid8-component.v1','synapse-lie.ssm-b-pingpong-component.v1','synapse-lie.ssm-q8-native-address-component.v1','synapse-lie.ssm-q8-tile128-component.v1','synapse-lie.ssm-q8-tap-cache-component.v1','synapse-lie.ssm-input-buffer-component.v1','synapse-lie.ssm-q8-token-buffer-component.v1','synapse-lie.ssm-buffer-stages-component.v1','synapse-lie.ssm-current-stages-component.v1','synapse-lie.ssm-lds-colour-component.v1')
    assert p['schema']==schema
    for name,digest in p['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    loaded=loaded_check(root,p)
    result=arrays.check(root,want)
    witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()]
    graph=[witness[i*4:(i+1)*4]for i in (7,8,9)]
    for sample in range(4):
        assert len({rows[sample]['q8_hex']for rows in graph})==1
        assert len({rows[sample]['input_hex']for rows in graph})==3
    assert all(any(graph[i][s]['parent_bits']!=graph[j][s]['parent_bits']for s in range(4))for i,j in ((0,1),(1,2),(0,2)))
    result.update(passed=True,loaded_codeobjects=loaded,changed_graph_inputs_independently_checked=True,
        normal_model_selected=False,model_inference=False,quality_assessed=False)
    return result


if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
    raise SystemExit(0 if out['passed']else 1)
