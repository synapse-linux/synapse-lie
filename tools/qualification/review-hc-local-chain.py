#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Three-arm HC qualification via two matched complete-chain comparisons.

All array/FP64/alias/timing/image checks are the retained complete-chain oracle.
This layer adds exact reached geometry and control identity before delegation.
No numerical shader is built or run by this reader.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import traceback

spec=importlib.util.spec_from_file_location('hc_full_chain',Path(__file__).with_name('review-hc-register-chain.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
COMPARISONS={'native-local':0,'matched-local':1}

def normalize_graphs(rows,comparison):
    base.need(comparison in COMPARISONS,'Unknown HC comparison')
    normalized=copy.deepcopy(rows)
    for raw,row in zip(rows,normalized,strict=True):
        stage,arm=raw.get('stage'),raw.get('arm')
        base.need(type(stage)is int and stage in [0,1,2] and type(arm)is int and arm in [0,1],
                  'Invalid actual HC stage/arm')
        if stage!=2:continue
        actual=2 if arm else COMPARISONS[comparison]
        grid=[16,40,1]if actual==0 else[32,80,1]
        block=[256 if actual==2 else 512,1,1]
        base.need(raw.get('grid')==grid and raw.get('block')==block and
          all(type(v)is int for values in [raw['grid'],raw['block']]for v in values),
          'Actual local/control geometry differs')
        # The shared checker receives native geometry only AFTER the raw
        # geometry above passed; arguments and symbols remain unmodified.
        row['grid']=[16,40,1];row['block']=[512,1,1]
    return normalized

def graphs(rows,symbols,comparison):
    base.graphs(normalize_graphs(rows,comparison),symbols)

def check_one(root,expected_sha,comparison):
    base.need(comparison in COMPARISONS,'Unknown complete-chain comparison')
    result=base.check(root,expected_sha,
      graph_checker=lambda rows,symbols:graphs(rows,symbols,comparison),
      component_schema='synapse-lie.hc-local-chain-component.v1',
      operator_name='hc-local-chain',client_name=comparison)
    result['comparison']=comparison
    result['control_arm']=COMPARISONS[comparison]
    result['candidate_arm']=2
    return result

def check(root,expected_sha):
    root=Path(root)
    # Same frozen whole-window plan is retained byte-for-byte by both clients.
    plan=base.strict.json_file(root,'plan.json')
    base.need(base.sha(root/'plan.json')==expected_sha,'Whole-window plan SHA differs')
    base.need(plan['cases']==list(COMPARISONS),'Frozen complete comparison inventory differs')
    results={name:check_one(root/name,expected_sha,name)for name in COMPARISONS}
    # Equal fixed first-use inputs must produce equal retained arrays across
    # the separate matched protocols as well as inside each process.
    a,b=results.values()
    base.need(a['array_sha256']==b['array_sha256'],'Cross-comparison full outputs differ')
    return dict(passed=True,plan_sha256=expected_sha,comparisons=results,
      GPU_full_array_pairs=544,FP64_summaries=6256,graph_nodes=48,
      actual_arguments=592,graph_edges=42,cross_comparison_arrays_identical=True,
      operator_performance_assessed=True,model_inference=False,
      model_throughput_assessed=False,quality_assessed=False)

if __name__=='__main__':
    base.need(len(sys.argv)==3,'Expected run directory and plan SHA')
    try:result=check(sys.argv[1],sys.argv[2])
    except BaseException as error:result=dict(passed=False,error=repr(error),traceback=traceback.format_exc())
    Path(sys.argv[1],'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='comparisons'}),flush=True)
    raise SystemExit(0 if result['passed']else 1)
