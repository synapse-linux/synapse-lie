# SPDX-License-Identifier: MIT
"""Frozen complete score/mask arrays, causal ranking, graph/image and timing review."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw)
    assert p['schema']=='synapse-lie.indexer-word-window.v1'
    assert p['cases']==['numerical']and p['performance_assessed']is False
    for name,pin in p['staged_sha256'].items():
        with(root/name).open('rb')as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==pin,name
    raw=(root/'numerical/plan.json').read_bytes()
    assert raw==(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
    assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
    ex=json.loads((root/'numerical/fixture-exit.json').read_bytes())
    assert ex['actual_exit_code']==0 and ex['timed_out']is False
    spec=importlib.util.spec_from_file_location('word_saved_review',root/'review-indexer-word.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    result=reader.check(root/'numerical',p['child_plan_sha256']['numerical'])
    assert result['passed']and result['exact_score_mask_bits']
    assert result['encoded_operand_records']==39 and result['full_array_comparisons']==78
    assert result['timed_full_array_comparisons']==672 and result['timed_lossless_reference_records']==168
    assert len(result['references'])==12 and len(result['loaded_codeobjects'])==3
    assert [row['context']for row in result['timing']]==[8192,32768,131072,262144]
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,
        full_array_pairs=78,encoded_operand_records=39,changed_input_graph_replays=3,
        case_results=dict(numerical=result),model_inference=False,
        model_performance_assessed=False,quality_assessed=False,performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];result=dict(passed=False,plan_sha256=want)
    try:result.update(check(root,want))
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))))
    raise SystemExit(0 if result['passed']else 1)
