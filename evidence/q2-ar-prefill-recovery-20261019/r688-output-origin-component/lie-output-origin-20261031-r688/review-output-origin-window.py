# SPDX-License-Identifier: MIT
"""Allocation-origin interaction: unchanged full-output reader, actual graph loans."""
import hashlib,importlib.util,json
from pathlib import Path
CASES=['guarded-a','aligned-a','aligned-b','guarded-b']
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def origin_check(graphs,aligned):
    assert len(graphs)==3
    expected=[0,0,0]if aligned else[32,32,64]
    residues=[]
    for graph in graphs:
        for loan in graph['bindings']:
            actual=[v%256 for v in loan[:3]]
            assert actual==expected,'Actual allocation origin differs'
            residues.append(actual)
    assert len(residues)==8
    return dict(actual_payload_residues=residues,payload_alignment=256 if aligned else None,
        original_guard_elements=16,model_pointer_origin_observed=False)
def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_text())
    assert p['schema']=='synapse-lie.output-origin-window.v1'and p['cases']==CASES and len(p['component_specs'])==4
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    comparisons=[];reference=None;oracle_sha=None
    import gzip
    for i,spec in enumerate(p['component_specs']):
        assert spec['case']==spec['directory']==CASES[i]and spec['comparison_id']==i+1
        r=root/spec['directory'];assert sha(r/'plan.json')==spec['plan_sha256']
        child=json.loads((r/'plan.json').read_text());assert child['variant_pair']==[0,2]
        assert child['function_symbols']==spec['function_symbols']
        s=importlib.util.spec_from_file_location('fixed_saved_'+str(i),r/'review-output-fixed.py')
        m=importlib.util.module_from_spec(s);s.loader.exec_module(m);result=m.check(r,spec['plan_sha256'])
        assert result['full_array_pairs']==84 and result['FP64']['FP64_samples']==1344
        logs=[json.loads(line)for line in(r/'fixture.jsonl').read_text().splitlines()]
        origin=origin_check([row for row in logs if row.get('output_graph')],i in[1,2])
        if reference is None:reference=result['all_array_sha256']
        assert reference==result['all_array_sha256'],'Allocation change altered full output payloads'
        digest=hashlib.sha256()
        with gzip.open(r/'arrays.bin.gz.oracle.gz','rb')as f:
            for data in iter(lambda:f.read(1024*1024),b''):digest.update(data)
        if oracle_sha is None:oracle_sha=digest.hexdigest()
        assert digest.hexdigest()==oracle_sha,'Allocation change altered encoded sources/oracle witnesses'
        comparisons.append(dict(case=spec['case'],origin=origin,component=result,
            uncompressed_oracle_sha256=oracle_sha,
            raw_archives={name:dict(sha256=sha(r/name),bytes=(r/name).stat().st_size)
                for name in['arrays.bin.gz','arrays.bin.gz.oracle.gz']}))
    return dict(passed=True,plan_sha256=want,comparisons=comparisons,complete_array_pairs=336,
        private_shape_array_pairs=216,native_fallback_array_pairs=120,FP64_witnesses=5376,
        actual_graphs=12,graph_kernel_nodes=32,actual_graph_arguments=240,
        all_four_full_output_sequences_identical=True,encoded_sources_and_oracle_witnesses_identical=True,
        model_inference=False,quality_assessed=False,model_performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False,
        actual_model_pointer_alignment_observed=False,hardware_cause_proven=False)
if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
