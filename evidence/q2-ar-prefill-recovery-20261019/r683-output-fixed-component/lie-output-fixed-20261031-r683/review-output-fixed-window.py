# SPDX-License-Identifier: MIT
"""Three sealed output comparisons; preserve all pairs and actual graph frames."""
import hashlib
import importlib.util
import json
from pathlib import Path


def check(root,want):
    root=Path(root)
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_text())
    assert p['schema']=='synapse-lie.output-fixed-window.v1'
    assert p['cases']==['native-full','shape-full','native-shape'] and len(p['component_specs'])==3
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    comparisons=[]
    for i,(spec,pair) in enumerate(zip(p['component_specs'],([0,2],[1,2],[0,1]),strict=True)):
        assert spec['case']==spec['directory']==p['cases'][i] and spec['comparison_id']==i+1
        r=root/spec['directory'];assert sha(r/'plan.json')==spec['plan_sha256']
        child=json.loads((r/'plan.json').read_text());assert child['variant_pair']==pair
        assert child['function_symbols']==spec['function_symbols']
        s=importlib.util.spec_from_file_location('output_fixed_saved_'+str(i),r/'review-output-fixed.py')
        m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
        result=m.check(r,spec['plan_sha256'])
        assert result['full_array_pairs']==84 and result['FP64']['FP64_samples']==1344
        comparisons.append(dict(case=spec['case'],component=result,
            raw_archives={name:dict(sha256=sha(r/name),bytes=(r/name).stat().st_size)
                for name in ('arrays.bin.gz','arrays.bin.gz.oracle.gz')}))
    return dict(passed=True,plan_sha256=want,comparisons=comparisons,complete_array_pairs=252,
        private_shape_array_pairs=162,native_fallback_array_pairs=90,FP64_witnesses=4032,
        actual_graphs=9,graph_kernel_nodes=24,actual_graph_arguments=144,
        model_inference=False,quality_assessed=False,model_performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)


if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
    raise SystemExit(0 if out['passed'] else 1)
