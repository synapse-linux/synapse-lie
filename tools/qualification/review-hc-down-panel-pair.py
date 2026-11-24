# SPDX-License-Identifier: MIT
"""Independent unchanged HC arrays/oracles, with the actual paired-panel grid."""
import importlib.util
import json
from pathlib import Path
import argparse

spec = importlib.util.spec_from_file_location('hc_panel_arrays',
    Path(__file__).with_name('review-hc-down-panel-pair-base.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
SCHEMA = 'synapse-lie.hc-down-panel-pair-component.v1'
ROWS = [96, 97, 127, 128, 1023, 1024, 2047, 2048, 2049] + [2048]*6


def graph_check(logs, names):
    return base.publication_graph_check(logs, names, ((5, 64, 1), (3, 64, 1)),
        candidate_four_pointer=True, parent_four_pointer=True)


def check(root, expected_sha):
    root = Path(root)
    plan = json.loads((root / 'plan.json').read_text())
    assert plan['axis'] == 'original-F16-B-tile-two-feature-panels'
    assert plan['variant_pair'] == [0, 1]
    names = plan['function_symbols']
    assert set(names) == {'parent', 'candidate'}
    assert all(type(name) is str and name.startswith('_ZN3lie8qwen_hip7hc_down')
               for name in names.values())
    assert names['parent'] != names['candidate']
    result = base.check(root, expected_sha,
        schema=SCHEMA, parent_kernels=1,
        graph_validator=lambda logs: graph_check(logs, (names['parent'], names['candidate'])))
    return dict(**result, axis=plan['axis'], variant_pair=[0, 1],
                native_panel_groups=5, candidate_panel_groups=[2, 2, 1],
                conditioning=dict(idle_ms_per_arm=500, graph_replays_per_arm=64,
                                  complete_calls_per_arm=192, excluded_from_events=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(args.root, args.plan_sha256)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps(result))
