#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Full original arrays/FP64 and actual four-pointer ABI,three matched controls."""
import importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('hc_numeric',Path(__file__).with_name('review-hc-down-chain.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
PAIRS={1:(0,2),2:(1,2),3:(0,1)}

def graph_check(logs,names,variants):
 assert variants in PAIRS.values()
 grids=tuple((2,32,1)if v==2 else(5,64,1)for v in variants)
 return base.publication_graph_check(logs,names,grids,candidate_four_pointer=True,parent_four_pointer=True)

def check(root,expected_sha):
 root=Path(root);p=json.loads((root/'plan.json').read_text())
 assert type(p['comparison_id'])is int and p['comparison_id']in PAIRS
 variants=PAIRS[p['comparison_id']];assert p['variant_pair']==list(variants)
 names=p['function_symbols'];assert set(names)=={'parent','candidate'}
 assert all(type(n)is str and n.startswith('_ZN3lie8qwen_hip7hc_down')for n in names.values())
 result=base.check(root,expected_sha,schema='synapse-lie.hc-down-reuse-component.v1',parent_kernels=1,
                   graph_validator=lambda logs:graph_check(logs,(names['parent'],names['candidate']),variants))
 return dict(**result,comparison_id=p['comparison_id'],variant_pair=list(variants),
             explicit_selected_shape_array_pairs=104,shared_native_fallback_array_pairs=16,
             conditioning=dict(idle_ms_per_arm=500,graph_replays_per_arm=64,complete_calls_per_arm=192,excluded_from_events=True))
