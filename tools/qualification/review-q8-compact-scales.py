# SPDX-License-Identifier: MIT
"""Original encoded oracle under a strict one-output/conditioned scope."""
import hashlib,importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('q8_original_pair_oracle',
    Path(__file__).with_name('review-q8-k-row-pairs.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
SCHEMA='synapse-lie.q8-compact-scales-component.v1'
SCOPES={SCHEMA:'mul_mat_vec_q8_k_compact_scales',
    'synapse-lie.q8-scale-publication-component.v1':'mul_mat_vec_q8_k_scale_publication',
    'synapse-lie.q8-local-owner-component.v1':'mul_mat_vec_q8_k_local_owner',
    'synapse-lie.q8-k-paired-transport-component.v1':'mul_mat_vec_q8_k_paired_transport'}
def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    plan=json.loads(raw);assert plan['schema']in SCOPES
    assert SCOPES[plan['schema']]in plan['graph_symbols']['candidate']
    assert 'mul_mat_vec_q8_k_cooperative'in plan['graph_symbols']['native']
    for name,wanted in plan['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,name
    assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
    result=original.check(root,want,component_schema=plan['schema'],candidate_threads=64,candidate_rows=1,
        conditioned=True,transcript_name='fixture.stdout.jsonl',loaded_subdir='')
    for rows in result['timing'].values():
        rows['candidate_ms_per_call']=rows.pop('paired_ms_per_call')
        for pair in rows['all_pairs']:pair['candidate_ms']=pair.pop('paired_ms')
    return result
if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
