# SPDX-License-Identifier: MIT
"""Synthetic rejection tests for the independent HC-up saved GPU-data reader.

No GPU arrays or model outputs are produced or qualified by these tests.
"""
import copy
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import hc_up_subwave_arrays as reader


def operands(pattern=0, salt=0):
    vectors = []
    for role, count in enumerate(reader.INPUT_COUNTS):
        index = np.arange(count, dtype=np.uint32)
        if role == 0:
            value = (((9 + index % 11) << 10) | ((index + salt * 13) % 1024) | ((index % 2) * 0x8000)).astype('<u2')
            if pattern == 1:
                value = (0x7bff | ((index % 2) * 0x8000)).astype('<u2')
            elif pattern == 2:
                value[index % 5 != 0] = 0
            elif pattern == 3:
                value = (1 + index % 1023 | ((index % 2) * 0x8000)).astype('<u2')
            elif pattern == 4:
                value = ((index % 2) * 0x8000).astype('<u2')
            elif pattern == 7:
                value = (0x3c00 | (((index // reader.RANK) % 2) * 0x8000)).astype('<u2')
        else:
            value = (((index % 2047).astype(np.int32) - 1023) / 256).astype('<f4')
            if pattern == 1:
                value = np.where(index % 2, -1024, 1024).astype('<f4')
            elif pattern == 2:
                value = np.where(index % 17, 0, np.where(index % 2, -1, 1)).astype('<f4')
            elif pattern == 4:
                value = ((index % 2) * 0x80000000).astype('<u4').view('<f4')
            elif pattern == 6:
                value = np.where(index % 11, ((index % 13).astype(np.int32) - 6) * 0.125, 1e-6).astype('<f4')
        vectors.append(value)
    return tuple(vectors)


def outputs(inputs, origin=reader.GUARD, injected=True, witness=True):
    expected, _ = reader.fp64_outputs(inputs, origin)
    result = [np.full(n, -83.125, dtype='<f4') for n in reader.COUNTS]
    for slot in range(3):
        if slot == 0 or (injected if slot == 1 else witness):
            result[slot][origin:origin + reader.PAYLOADS[slot]] = expected[slot].astype('<f4')
    return result


def graph_events():
    names = [['native-normal', 'native-witness'], ['private-normal', 'private-witness']]
    records = []
    for label, count, arm, witness in [('changed', 2, None, True), ('timing-0', 16, 0, False), ('timing-1', 16, 1, False)]:
        for bank in range(count):
            actual_arm = bank if arm is None else arm
            base = 0x100000000 + ((0 if arm is None else bank + 1) << 25)
            pointers = [base, base + 0x800000, base + 0x810000, base + 0x820000,
                        base + 0x1000000 + actual_arm * 0x100000,
                        base + 0x1010000 + actual_arm * 0x100000,
                        base + 0x1020000 + actual_arm * 0x100000 if witness else 0]
            sizes = reader.REQUIRED_BYTES if witness else (*reader.REQUIRED_BYTES[:6], 0)
            records.append(dict(graph_bank=label, bank=bank, injected=True, witness=witness,
                                pointers=pointers, bytes=list(sizes)))
            records.append(dict(graph_node=label, bank=bank, arm=actual_arm,
                symbol=names[actual_arm][int(witness)], grid=[160 if actual_arm else 320, 1, 1],
                block=[256, 1, 1], dynamic_lds=0, arguments=pointers.copy()))
        records.extend(dict(graph_edge=label, **{'from': bank, 'to': bank + 1}) for bank in range(count - 1))
    return records, names


def write_synthetic_archive(path):
    """Exercise the full parser; these FP64-generated arrays are not GPU data."""
    previous, references = None, {}
    with gzip.open(path, 'wb', compresslevel=1) as stream:
        stream.write(b'LIEHCUSW')
        for ident, spec in enumerate(reader.expected_headers()):
            kind, ref, pattern, origin, injected, witness = spec
            values = None
            if kind != 2:
                if 20 <= ident < 23:
                    source = operands() if previous is None else previous
                    values = (source[0], *(array * np.float32(0.5) + np.float32((ident - 19) * 0.125) for array in source[1:]))
                    previous = values
                else:
                    values = operands(pattern, ref + 23 if kind == 1 else 0)
                result = outputs(values, origin, bool(injected), bool(witness))
                if kind == 1:
                    references[ident] = result
            else:
                result = references[ref]
            lengths = (0, 0, 0, 0) if kind == 2 else reader.INPUT_COUNTS
            stream.write(struct.pack('<16Q', ident, *spec, *lengths, *reader.COUNTS, 0, 0))
            if values is not None:
                for array in values:
                    stream.write(array.tobytes())
            for array in result:
                stream.write(array.tobytes())
                stream.write(array.tobytes())


class ReaderControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = operands()
        cls.output = outputs(cls.inputs)

    def test_full_destinations_and_fp64(self):
        report = reader.numerical_record(self.inputs, self.output, self.output, 128, True, True)
        self.assertEqual(report['FP64_rows_by_destination'], [2560, 40, 10240])

    def test_optional_outputs_and_origins(self):
        for origin, injected, witness in [(4, True, True), (16, True, True),
                                         (128, False, False), (128, False, True), (128, True, False)]:
            with self.subTest(origin=origin, injected=injected, witness=witness):
                value = outputs(self.inputs, origin, injected, witness)
                reader.numerical_record(self.inputs, value, value, origin, injected, witness)

    def test_one_bit_every_destination_and_guard(self):
        for slot in range(3):
            for index in (0, 128, 128 + reader.PAYLOADS[slot] - 1, reader.COUNTS[slot] - 1):
                with self.subTest(slot=slot, index=index):
                    changed = [array.copy() for array in self.output]
                    changed[slot].view('<u4')[index] ^= 1
                    with self.assertRaises(ValueError):
                        reader.exact_outputs(self.output, changed, 128, True, True)

    def test_shared_wrong_outputs_not_only_pair_equivalence(self):
        for slot in range(3):
            value = [array.copy() for array in self.output]
            value[slot][128] += np.float32(1000)
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                reader.numerical_record(self.inputs, value, value, 128, True, True)

    def test_shape_type_nonfinite_and_disabled_write(self):
        for defect in ('shape', 'dtype', 'nan', 'infinity', 'disabled', 'guard', 'origin'):
            value = [array.copy() for array in self.output]
            origin, injected = 128, True
            if defect == 'shape': value[0] = value[0][:-1]
            elif defect == 'dtype': value[0] = value[0].astype('<f8')
            elif defect == 'nan': value[0][128] = np.nan
            elif defect == 'infinity': value[1][128] = np.inf
            elif defect == 'disabled': injected = False
            elif defect == 'guard': value[2][0] = 0
            else: origin = 3
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                reader.exact_outputs(value, value, origin, injected, True)

    def test_signed_zero_bit_change(self):
        value = [array.copy() for array in self.output]
        value[0][128] = np.float32(0)
        changed = [array.copy() for array in value]
        changed[0][128] = np.float32(-0.0)
        with self.assertRaises(ValueError):
            reader.exact_outputs(value, changed, 128, True, True)

    def test_all_declared_operand_patterns(self):
        for pattern in (0, 1, 2, 3, 4, 6, 7):
            with self.subTest(pattern=pattern):
                values = operands(pattern)
                reader.operand_pattern(values, pattern)
                output = outputs(values)
                reader.numerical_record(values, output, output, 128, True, True)

    def test_lost_special_case_pattern(self):
        for pattern in (1, 2, 3, 4, 6, 7):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                reader.operand_pattern(self.inputs, pattern)

    def test_archive_envelope_scope(self):
        headers = reader.expected_headers()
        self.assertEqual(len(headers), 263)
        self.assertEqual(sum(spec[0] != 2 for spec in headers), 39)
        self.assertEqual(sum(spec[0] == 2 for spec in headers), 224)
        with self.assertRaises(ValueError): reader.read_exact(io.BytesIO(b'abc'), 4)

    def test_complete_synthetic_archive_reader(self):
        with tempfile.TemporaryDirectory(prefix='lie-hcu-reader-') as directory:
            path = Path(directory) / 'synthetic-arrays.gz'
            write_synthetic_archive(path)
            report = reader.scan_archive(path)
            self.assertEqual(report['records'], 263)
            self.assertEqual(report['encoded_operand_cases'], 39)
            self.assertEqual(report['timed_complete_arrays'], 1344)
            self.assertEqual(report['distinct_timing_weight_banks'], 16)
            self.assertEqual(report['FP64_rows_by_destination'], [39 * 2560, 37 * 40, 21 * 10240])
            self.assertFalse(report['model_inference'])

    def test_archive_header_defects(self):
        good = [0, *reader.expected_headers()[0], *reader.INPUT_COUNTS, *reader.COUNTS, 0, 0]
        with tempfile.TemporaryDirectory(prefix='lie-hcu-header-') as directory:
            path = Path(directory) / 'header.gz'
            for field in range(16):
                header = good.copy()
                header[field] += 1
                with gzip.open(path, 'wb') as stream:
                    stream.write(b'LIEHCUSW')
                    stream.write(struct.pack('<16Q', *header))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    reader.scan_archive(path)
            with gzip.open(path, 'wb') as stream:
                stream.write(b'LIEHCUXX')
            with self.assertRaises(ValueError): reader.scan_archive(path)

    def test_actual_graph_roles(self):
        events, names = graph_events()
        self.assertEqual(reader.graph_contract(events, names),
                         dict(graphs=3, nodes=34, edges=31, explicit_arguments=238))

    def test_graph_defects(self):
        original, names = graph_events()
        for defect in ('missing', 'duplicate', 'function', 'arm', 'grid', 'block', 'lds',
                       'arg', 'bytes', 'null', 'alignment', 'overflow', 'overlap',
                       'optional', 'edge', 'direction', 'order', 'operand', 'alias'):
            events = copy.deepcopy(original)
            bank = next(r for r in events if r.get('graph_bank') == 'timing-0')
            node = next(r for r in events if r.get('graph_node') == 'timing-0')
            edge = next(r for r in events if r.get('graph_edge') == 'timing-0')
            if defect == 'missing': events.remove(node)
            elif defect == 'duplicate': events.append(copy.deepcopy(node))
            elif defect == 'function': node['symbol'] = names[1][0]
            elif defect == 'arm': node['arm'] = 1
            elif defect == 'grid': node['grid'][0] = 320 * 2
            elif defect == 'block': node['block'][0] = 128
            elif defect == 'lds': node['dynamic_lds'] = 4
            elif defect == 'arg': node['arguments'][0] += 8
            elif defect == 'bytes': bank['bytes'][0] -= 1
            elif defect == 'null': bank['pointers'][0] = node['arguments'][0] = 0
            elif defect == 'alignment': bank['pointers'][1] = node['arguments'][1] = bank['pointers'][1] + 4
            elif defect == 'overflow': bank['pointers'][0] = node['arguments'][0] = 2**64 - 8
            elif defect == 'overlap': bank['pointers'][4] = node['arguments'][4] = bank['pointers'][0]
            elif defect == 'optional': bank['witness'] = True
            elif defect == 'edge': events.remove(edge)
            elif defect == 'direction': edge['to'] = edge['from']
            elif defect == 'order': edge['to'] += 1
            elif defect == 'operand':
                b = next(r for r in events if r.get('graph_bank') == 'timing-1')
                n = next(r for r in events if r.get('graph_node') == 'timing-1')
                b['pointers'][0] = n['arguments'][0] = b['pointers'][0] + 8
            else:
                b = next(r for r in events if r.get('graph_bank') == 'timing-1')
                n = next(r for r in events if r.get('graph_node') == 'timing-1')
                b['pointers'][4] = n['arguments'][4] = bank['pointers'][4]
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                reader.graph_contract(events, names)

    def test_timing_orders_and_all_samples(self):
        events = [dict(timing_round=i, warmup=i < 2, first=i % 2, calls=192,
                       conditioning_replays=128, native_ms=20 + i, candidate_ms=19 + i)
                  for i in range(14)]
        result = reader.timing_contract(events)
        self.assertEqual((result['measured_pairs'], result['declared_warmup_pairs'], result['faster_pairs']), (12, 2, 12))
        self.assertEqual(len(result['all_pairs']), 14)
        for defect in ('missing', 'duplicate', 'warmup', 'order', 'calls', 'conditioning', 'nan', 'zero'):
            broken = copy.deepcopy(events)
            if defect == 'missing': broken.pop()
            elif defect == 'duplicate': broken[-1] = broken[0]
            elif defect == 'warmup': broken[2]['warmup'] = True
            elif defect == 'order': broken[2]['first'] = 1
            elif defect == 'calls': broken[2]['calls'] -= 16
            elif defect == 'conditioning': broken[2]['conditioning_replays'] = 127
            elif defect == 'nan': broken[2]['candidate_ms'] = math.nan
            else: broken[2]['native_ms'] = 0
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                reader.timing_contract(broken)

    def test_loaded_image_roles_and_rejections(self):
        with tempfile.TemporaryDirectory(prefix='lie-hcu-images-') as directory:
            root = Path(directory)
            expected = {}
            report = dict(passed=True, memory_objects_observed=2, targets=[])
            for role, suffix in [('parent', b'parent'), ('candidate', b'candidate')]:
                image = b'\x7fELF' + bytes(60) + suffix
                expected[role] = dict(bytes=len(image), sha256=hashlib.sha256(image).hexdigest())
                (root / ('expected-' + role + '.hsaco')).write_bytes(image)
                (root / ('loaded-' + role + '-storage.hsaco')).write_bytes(image + b'padding')
                report['targets'].append(dict(name=role, expected_prefix_bytes=len(image), loaded_storage_bytes=len(image) + 7))
            report_path = root / 'loaded-codeobjects.json'
            report_path.write_text(json.dumps(report))
            self.assertEqual(set(reader.loaded_images(root, expected)), {'parent', 'candidate'})
            for defect in ('failure', 'empty', 'duplicate', 'extent', 'storage', 'role', 'hash', 'bytes', 'ELF'):
                changed, pins = copy.deepcopy(report), copy.deepcopy(expected)
                target = root / 'loaded-candidate-storage.hsaco'
                original = target.read_bytes()
                expected_file = root / 'expected-candidate.hsaco'
                original_expected = expected_file.read_bytes()
                if defect == 'failure': changed['passed'] = False
                elif defect == 'empty': changed['memory_objects_observed'] = 0
                elif defect == 'duplicate': changed['targets'][1] = changed['targets'][0]
                elif defect == 'extent': changed['targets'][0]['expected_prefix_bytes'] -= 1
                elif defect == 'storage': changed['targets'][0]['loaded_storage_bytes'] += 1
                elif defect == 'role': pins.pop('candidate')
                elif defect == 'hash': pins['candidate']['sha256'] = '0' * 64
                elif defect == 'bytes': target.write_bytes(original[:64] + b'x' + original[65:])
                else: expected_file.write_bytes(b'fake' + original_expected[4:])
                report_path.write_text(json.dumps(changed))
                with self.subTest(defect=defect), self.assertRaises(ValueError):
                    reader.loaded_images(root, pins)
                target.write_bytes(original)
                expected_file.write_bytes(original_expected)
            report_path.write_text(json.dumps(report))
            reader.loaded_images(root, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
