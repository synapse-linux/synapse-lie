# SPDX-License-Identifier: MIT
"""Unchanged full-array oracle plus actual packed grid and three-role plan."""
import argparse
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('hc_packed_numeric',Path(__file__).with_name('review-hc-down-packed-base.py'))
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
SCHEMA='synapse-lie.hc-down-packed-component.v1'
ROWS=[96,97,127,128,1023,1024,2047,2048,2049]+[2048]*6
AXES={0:'native-padded-BK256-vs-packed-wide-BK256',1:'packed-token-reuse-BK256'}


def graph_check(logs,names):
    assert len(names)==2 and all(type(x)is str and x.startswith('_ZN3lie8qwen_hip7hc_down') for x in names)
    assert names[0]!=names[1]
    return base.publication_graph_check(logs,names,((5,64,1),(5,32,1)),
        candidate_four_pointer=True,parent_four_pointer=True)


def check(root,expected_sha):
    root=Path(root)
    p=json.loads((root/'plan.json').read_bytes())
    pair=p['variant_pair']
    assert pair in ([0,2],[1,2]) and p['axis']==AXES[pair[0]]
    names=p['function_symbols']
    assert set(names)=={'parent','candidate'}
    result=base.check(root,expected_sha,schema=SCHEMA,parent_kernels=1,
        graph_validator=lambda logs:graph_check(logs,(names['parent'],names['candidate'])))
    assert result['full_array_pairs']==120 and result['private_candidate_array_pairs']==104
    assert result['native_fallback_array_pairs']==16 and result['fp64_witnesses']==216
    return dict(**result,axis=p['axis'],variant_pair=pair,
        conditioning=dict(idle_ms_per_arm=500,graph_replays_per_arm=64,
            complete_calls_per_arm=192,excluded_from_events=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=check(args.root,args.plan_sha256)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result,stream,indent=2)
            stream.write('\n')
    print(json.dumps(result))
