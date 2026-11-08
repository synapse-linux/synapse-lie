# SPDX-License-Identifier: MIT
"""Synthetic GGUF/file checks only. No model inference, GPU, or real weights."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tools/qualification/qwen_f32_stack_inputs.py'
READER = ROOT / 'tools/glm53-inspect-header.py'
spec = importlib.util.spec_from_file_location('stack_inputs', SOURCE)
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)
catalog = runpy.run_path(str(READER))['catalog']


class StackInputFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.model = self.home / 'synthetic.gguf'
        # Deliberately put the tensors in reverse catalog order. Stacking must
        # follow the actual loader's router/shared and alpha/beta part order.
        tensors = [(name, shape) for parts in inputs.STACKS.values() for name, shape in parts][::-1]
        header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), 0)
        payload = bytearray()
        self.parts, rows = {}, []
        for index, (name, shape) in enumerate(tensors):
            count = 1
            for dim in shape:
                count *= dim
            # Non-half-exact value, smallest F32 subnormal, signed zero, F16
            # overflow-range finite F32: copies must preserve every source bit.
            pattern = struct.pack('<4I', 0x3f800001 + index, 1, 0x80000000, 0x47800001)
            raw = pattern * (count // 4)
            self.assertEqual(len(raw), count * 4)
            offset = len(payload)
            encoded = name.encode()
            header += struct.pack('<Q', len(encoded)) + encoded + struct.pack('<I', len(shape))
            header += struct.pack('<' + 'Q' * len(shape), *shape) + struct.pack('<IQ', 0, offset)
            rows.append(dict(name=name, shape=list(shape), bytes=len(raw), offset=offset,
                             type=0, sha256=inputs.digest(raw)))
            payload.extend(raw)
            self.parts[name] = raw
        self.catalog_bytes = len(header)
        self.data_offset = (len(header) + 31) // 32 * 32
        self.model.write_bytes(header + b'\0' * (self.data_offset - len(header)) + payload)
        self.plan = dict(schema=inputs.SCHEMA, payload_bytes=inputs.PAYLOAD_BYTES,
                         model_path=str(self.model), model_identity=inputs.identity(self.model.stat()),
                         catalog_bytes=len(header), catalog_sha256=inputs.digest(header),
                         catalog_reader_sha256=inputs.digest(READER.read_bytes()), tensors=rows)

    def run_copy(self, plan=None, reader=catalog, name='out'):
        return inputs.extract(plan or self.plan, reader, self.home / name)

    def test_exact_stack_bytes_order_guards_and_model_metadata(self):
        result = self.run_copy()
        self.assertTrue(result['passed'])
        self.assertEqual(inputs.identity(self.model.stat()), self.plan['model_identity'])
        self.assertEqual(result['original_tensor_payload_bytes_read'], inputs.PAYLOAD_BYTES)
        self.assertFalse(result['value_conversion'])
        self.assertFalse(result['numerical_or_quality_or_performance_qualified'])
        for stack in result['stacks']:
            expected = b''.join(self.parts[n] for n, _ in inputs.STACKS[stack['role']])
            raw = (self.home / 'out' / stack['filename']).read_bytes()
            self.assertEqual(raw, expected)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), stack['sha256'])
        self.assertTrue((self.home / 'out/inputs.json').is_file())

    def test_schema_census_shape_type_and_offset_refusals(self):
        mutations = [lambda p: p.update(schema='other'),
                     lambda p: p.update(payload_bytes=1),
                     lambda p: p.update(catalog_bytes=inputs.LIMIT + 1),
                     lambda p: p['tensors'].pop(),
                     lambda p: p['tensors'].append(copy.deepcopy(p['tensors'][0])),
                     lambda p: p['tensors'][0].update(type=1),
                     lambda p: p['tensors'][0].update(shape=[2560, 47]),
                     lambda p: p['tensors'][0].update(bytes=4),
                     lambda p: p['tensors'][0].update(offset=-4),
                     lambda p: p['tensors'][0].update(offset=1),
                     lambda p: p['tensors'][0].update(sha256='z' * 64)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                plan = copy.deepcopy(self.plan)
                mutate(plan)
                with self.assertRaises(ValueError):
                    self.run_copy(plan)
                self.assertFalse((self.home / 'out').exists())

    def test_identity_header_and_tensor_hash_refusals(self):
        for change in ('identity', 'header_extent', 'header_hash', 'payload_hash', 'catalog_offset'):
            with self.subTest(change=change):
                plan = copy.deepcopy(self.plan)
                if change == 'identity':
                    plan['model_identity']['st_ino'] += 1
                elif change == 'header_extent':
                    plan['catalog_bytes'] -= 1
                elif change == 'header_hash':
                    plan['catalog_sha256'] = '0' * 64
                elif change == 'payload_hash':
                    plan['tensors'][0]['sha256'] = '0' * 64
                else:
                    plan['tensors'][0]['offset'] += 4
                name = 'bad-' + change
                with self.assertRaises(ValueError):
                    self.run_copy(plan, name=name)
                self.assertFalse((self.home / name / 'inputs.json').exists())

    def test_original_file_symlink_refused(self):
        link = self.home / 'model-link'
        link.symlink_to(self.model)
        plan = copy.deepcopy(self.plan)
        plan['model_path'] = str(link)
        with self.assertRaises(OSError):
            self.run_copy(plan)

    def test_no_overwrite_or_destination_symlink(self):
        self.run_copy()
        with self.assertRaises(ValueError):
            self.run_copy()
        (self.home / 'output-link').symlink_to(self.home / 'out')
        with self.assertRaises(ValueError):
            self.run_copy(name='output-link')
        (self.home / 'dangling-link').symlink_to(self.home / 'absent')
        with self.assertRaises(ValueError):
            self.run_copy(name='dangling-link')

    def test_nonfinite_original_payload_refused(self):
        row = self.plan['tensors'][0]
        with self.model.open('r+b') as file:
            file.seek(self.data_offset + row['offset'])
            file.write(struct.pack('<I', 0x7fc00000))
        self.plan['model_identity'] = inputs.identity(self.model.stat())
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.run_copy()
        self.assertFalse((self.home / 'out/inputs.json').exists())

    def test_truncated_original_extent_refused(self):
        with self.model.open('r+b') as file:
            file.truncate(self.model.stat().st_size - 4)
        self.plan['model_identity'] = inputs.identity(self.model.stat())
        with self.assertRaisesRegex(ValueError, 'extent'):
            self.run_copy()
        self.assertFalse((self.home / 'out').exists())

    def test_original_path_replacement_detected(self):
        def replace_after_header(stream):
            result = catalog(stream)
            self.model.rename(self.home / 'old-inode')
            self.model.write_bytes(b'replaced only inside this private fixture')
            return result
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            self.run_copy(reader=replace_after_header)
        self.assertFalse((self.home / 'out/inputs.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
