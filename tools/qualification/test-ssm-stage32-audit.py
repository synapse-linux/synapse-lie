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
spec = importlib.util.spec_from_file_location('ssm_cu_auditor', Q / 'ssm-stage32-audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def fixture():
    data = json.loads((Q / 'ssm_cu_mode/native-ABI-fixture.json').read_bytes())
    assert data['schema'] == 'lie.ssm-native-ABI-fixture.v1'
    native = data['native_metadata']
    candidate = copy.deepcopy(native)
    for role, row in candidate.items():
        name = row['.name'].replace('DenseF16SsmGrid4FixedKernel', 'DenseF16SsmStage32Kernel')
        name = name.replace('SsmConvBoundaryKernel', 'SsmStage32BoundaryKernel')
        name = name.replace('KernelILi256ELi128ELi2','KernelILi256ELi128ELi1')
        row.update({'.name': name, '.symbol': name + '.kd', '.workgroup_processor_mode': 1})
        row['.group_segment_fixed_size'] = 36864 if role == 'projection' else 0
    return native, candidate


def stage_fixture(candidate):
    # Deliberately synthetic CPU parser control; not an ELF or a GPU result.
    opcodes = [('s_cmpk_eq_i32 s6, 0x13c0' if candidate else 's_cmpk_gt_u32 s5, 0x4d', '00000000'),
               ('s_add_u32 s6, s6, 64' if candidate else 's_add_i32 s5, s5, 2', '00000000')]
    start = len(opcodes) * 4
    opcodes += [('v_wmma_f32_16x16x16_f16 v0, v1, v2, v0', '00000000')] * (32 if candidate else 64)
    opcodes += [('s_barrier', 'BFBD0000')] * 2
    at = len(opcodes) * 4
    opcodes += [('s_branch loop', f'{0xBFA00000 | (((start-at-4)//4)&65535):08X}')]
    if candidate:
        opcodes += [('v_wmma_f32_16x16x16_f16 v0, v1, v2, v0', '00000000')] * 32
        opcodes += [('s_barrier', 'BFBD0000')] * 2
    text = '\n'.join(f'  {op} // {i*4:012X}: {word}' for i,(op,word) in enumerate(opcodes))
    counted = dict(address=0, byte_size=len(opcodes)*4, full_function_byte_coverage=True,
        instructions={'v_wmma_f32_16x16x16_f16':64, 's_barrier':4 if candidate else 2})
    return counted, text


class CuAudit(unittest.TestCase):
    def test_repeated_loop_and_peeled_final_panel_are_distinct(self):
        for candidate in (False, True):
            counted, text = stage_fixture(candidate)
            row = audit.stage_loop_audit(counted, text, 'candidate' if candidate else 'native')
            self.assertEqual(row['matrix_loop']['WMMA'], 32 if candidate else 64)
            self.assertEqual(row['peeled_WMMA_packets'], 32 if candidate else 0)
            self.assertFalse(row['dynamic_instruction_counts_measured'])
            for defect in ('coverage', 'total_matrix', 'total_barriers', 'loop_target',
                           'loop_matrix', 'exit_compare', 'panel_advance'):
                bad = copy.deepcopy(counted); changed = text
                if defect == 'coverage': bad['full_function_byte_coverage'] = False
                elif defect == 'total_matrix': bad['instructions']['v_wmma_f32_16x16x16_f16'] -= 1
                elif defect == 'total_barriers': bad['instructions']['s_barrier'] -= 1
                elif defect == 'loop_target': changed = changed.replace('BFA0FF', 'BFA000')
                elif defect == 'loop_matrix': changed = changed.replace('v_wmma_f32', 'v_not_wmma', 1)
                elif defect == 'exit_compare': changed = changed.replace('0x13c0' if candidate else '0x4d', '0x13c1')
                else: changed = changed.replace('s6, s6, 64' if candidate else 's5, s5, 2', 's6, s6, 65')
                with self.subTest(candidate=candidate, defect=defect), self.assertRaises(AssertionError):
                    audit.stage_loop_audit(bad, changed, 'candidate' if candidate else 'native')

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
            for field, value in [('.workgroup_processor_mode', 0),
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
