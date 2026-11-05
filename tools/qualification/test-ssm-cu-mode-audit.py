# SPDX-License-Identifier: MIT
"""CPU metadata controls, not a compiled candidate or GPU qualification."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
spec = importlib.util.spec_from_file_location('ssm_cu_auditor', Q / 'ssm-cu-mode-audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def fixture():
    data = json.loads((Q / 'ssm_cu_mode/native-ABI-fixture.json').read_bytes())
    assert data['schema'] == 'lie.ssm-native-ABI-fixture.v1'
    native = data['native_metadata']
    candidate = copy.deepcopy(native)
    for role, row in candidate.items():
        name = row['.name'].replace('DenseF16SsmGrid4FixedKernel', 'DenseF16SsmCuModeKernel')
        name = name.replace('SsmConvBoundaryKernel', 'SsmCuModeBoundaryKernel')
        row.update({'.name': name, '.symbol': name + '.kd', '.workgroup_processor_mode': 0})
    return native, candidate


class CuAudit(unittest.TestCase):
    def test_explicit_and_hidden_arguments_remain_distinct(self):
        native, candidate = fixture()
        report = audit.validate_pair(native, candidate)
        self.assertEqual(report['projection']['explicit_arguments'], 12)
        self.assertEqual(report['projection']['hidden_arguments'], 0)
        self.assertEqual(report['projection']['kernarg_bytes'], 160)
        self.assertEqual(report['boundary']['explicit_arguments'], 7)
        self.assertEqual(report['boundary']['hidden_arguments'], 13)
        self.assertEqual(report['boundary']['kernarg_bytes'], 304)
        self.assertEqual(native['boundary']['.max_flat_workgroup_size'], 1024)
        self.assertEqual(native['projection']['.max_flat_workgroup_size'], 256)

    def test_wrong_ABI_and_execution_mode_fail(self):
        native, candidate = fixture()
        for role in ('projection', 'boundary'):
            for field, value in [('.workgroup_processor_mode', 1),
                                 ('.workgroup_processor_mode', False),
                                 ('.wavefront_size', 64),
                                 ('.kernarg_segment_size', 44),
                                 ('.kernarg_segment_align', 4),
                                 ('.max_flat_workgroup_size', 512),
                                 ('.uses_dynamic_stack', True),
                                 ('.vgpr_spill_count', -1),
                                 ('.private_segment_fixed_size', True)]:
                bad = copy.deepcopy(candidate)
                bad[role][field] = value
                with self.subTest(role=role, field=field, value=value), self.assertRaises(AssertionError):
                    audit.validate_pair(native, bad)
            for defect in ('drop_argument', 'change_offset', 'change_size', 'change_kind'):
                bad = copy.deepcopy(candidate)
                args = bad[role]['.args']
                if defect == 'drop_argument':
                    args.pop()
                elif defect == 'change_offset':
                    args[-1]['.offset'] += 8
                elif defect == 'change_size':
                    args[-1]['.size'] += 8
                else:
                    args[-1]['.value_kind'] = 'different_kind'
                with self.subTest(role=role, defect=defect), self.assertRaises(AssertionError):
                    audit.validate_pair(native, bad)
        # Resource changes are measured facts, not an invented occupancy win or
        # an automatic algorithm veto. The later full GPU/timing gate decides.
        changed = copy.deepcopy(candidate)
        changed['projection']['.vgpr_count'] += 1
        changed['projection']['.private_segment_fixed_size'] = 16
        report = audit.validate_pair(native, changed)
        self.assertEqual(report['projection']['resources']['candidate']['.private_segment_fixed_size'], 16)
        self.assertFalse(report['projection']['physical_occupancy_or_bandwidth_measured'])

    def test_only_reached_native_and_two_private_functions_are_selected(self):
        native, candidate = fixture()
        rows = lambda pair: {row['.name']: row for row in pair.values()}
        self.assertEqual(audit.roles(rows(native), candidate=False), native)
        self.assertEqual(audit.roles(rows(candidate), candidate=True), candidate)
        with self.assertRaises(ValueError):
            audit.roles(rows(native), candidate=True)
        with self.assertRaises(ValueError):
            audit.roles(rows(candidate), candidate=False)
        for defect in ('missing', 'old_native', 'bad_descriptor', 'extra_kernel', 'ambiguous_projection'):
            bad = copy.deepcopy(rows(candidate))
            projection = candidate['projection']['.name']
            if defect == 'missing':
                del bad[projection]
            elif defect == 'old_native':
                bad = rows(copy.deepcopy(native))
            elif defect == 'bad_descriptor':
                bad[projection]['.symbol'] = native['projection']['.symbol']
            elif defect == 'extra_kernel':
                bad['unrelated'] = copy.deepcopy(native['boundary'])
            else:
                bad[projection + '_other'] = copy.deepcopy(candidate['projection'])
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                audit.roles(bad, candidate=True)


if __name__ == '__main__':
    unittest.main()
