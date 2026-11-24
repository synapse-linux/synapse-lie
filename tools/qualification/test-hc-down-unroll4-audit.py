# SPDX-License-Identifier: MIT
"""Mutate the complete retained real HC metadata; never synthesize GPU evidence."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_unroll4_audit', H / 'hc-down-unroll4-audit.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def run(record):
    original = json.loads(Path(record).read_bytes())['metadata']
    assert original['.name'] == m.NATIVE
    candidate = copy.deepcopy(original)
    candidate['.name'], candidate['.symbol'] = m.CANDIDATE, m.CANDIDATE + '.kd'
    good = m.validate_pair(original, candidate)
    assert good['unchanged_full_ABI'] and good['explicit_arguments'] == 4
    refused = 0

    def reject(value):
        nonlocal refused
        try:
            m.validate_pair(original, value)
        except (AssertionError, KeyError, TypeError):
            refused += 1
        else:
            raise AssertionError('Invalid HC static metadata accepted')

    for key, value in [('.name', m.NATIVE), ('.symbol', 'wrong.kd'),
                       ('.kernarg_segment_size', 40), ('.kernarg_segment_align', 16),
                       ('.wavefront_size', 64), ('.max_flat_workgroup_size', 128),
                       ('.uniform_work_group_size', 0), ('.workgroup_processor_mode', 0),
                       ('.workgroup_processor_mode', True), ('.group_segment_fixed_size', 0),
                       ('.uses_dynamic_stack', True), ('.uses_dynamic_stack', 0),
                       ('.private_segment_fixed_size', 4), ('.vgpr_spill_count', 1),
                       ('.sgpr_spill_count', 1), ('.vgpr_count', 0), ('.vgpr_count', -1),
                       ('.vgpr_count', 138.0), ('.sgpr_count', -1),
                       ('.kernarg_segment_size', 32.0), ('.max_flat_workgroup_size', 256.0)]:
        bad = copy.deepcopy(candidate)
        bad[key] = value
        reject(bad)
    for index in range(4):
        for key, value in [('.offset', 99), ('.size', 4), ('.size', 8.0),
                           ('.value_kind', 'by_value'), ('.address_space', 'private'),
                           ('.actual_access', 'read_write')]:
            bad = copy.deepcopy(candidate)
            bad['.args'][index][key] = value
            reject(bad)
    for args in (candidate['.args'][:-1], candidate['.args'] + [candidate['.args'][-1]],
                 list(reversed(candidate['.args']))):
        bad = copy.deepcopy(candidate)
        bad['.args'] = args
        reject(bad)
    assert refused == 48
    return dict(passed=True, CPU_only=True, GPU_used=False,
                actual_retained_metadata_used=True, negative_controls=refused,
                candidate_metadata_is_a_test_fixture=True, actual_candidate_ISA_tested=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-metadata', required=True, type=Path)
    a = parser.parse_args()
    print(json.dumps(run(a.native_metadata)))
