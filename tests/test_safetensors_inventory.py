#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic metadata fixtures; no weights, GPU, or model forward."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('inventory', ROOT / 'tools/inspect-safetensors.py')
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.name = 'language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight'
        self.header = {self.name: {'dtype': 'U32', 'shape': [2, 2], 'data_offsets': [0, 16]}}

    def write(self, header=None, mapping=None):
        raw = json.dumps(self.header if header is None else header).encode()
        # Uninterpreted fixture payload: the inspector should only use its extent.
        (self.root / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(16))
        index = {'weight_map': mapping or {self.name: 'model.safetensors'}, 'metadata': {'total_size': 16}}
        (self.root / 'model.safetensors.index.json').write_text(json.dumps(index))

    def test_metadata_and_symlink(self):
        self.write()
        actual = self.root / 'blob'
        (self.root / 'model.safetensors').rename(actual)
        (self.root / 'model.safetensors').symlink_to(actual.name)
        result = inventory.inspect(self.root)
        self.assertEqual(result['tensor_count'], 1)
        self.assertEqual(result['tensor_categories'], {'ple_table': 16})
        self.assertEqual(result['tensor_bytes'], 16)
        self.assertFalse(result['tensor_payload_read'])
        self.assertFalse(result['whole_weight_hashes'])

    def test_duplicate_json_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'):
            inventory.decode(b'{"weight_map":{},"weight_map":{}}')

    def test_header_cap(self):
        self.write()
        (self.root / 'model.safetensors').write_bytes(struct.pack('<Q', inventory.HEADER_LIMIT + 1))
        with self.assertRaisesRegex(ValueError, 'Metadata byte limit'):
            inventory.inspect(self.root)

    def test_shape_and_extent(self):
        self.header[self.name]['shape'] = [8, 8]
        self.write()
        with self.assertRaisesRegex(ValueError, 'shape/offset/file extent'):
            inventory.inspect(self.root)

    def test_index_filename(self):
        self.write(mapping={self.name: '../model.safetensors'})
        with self.assertRaisesRegex(ValueError, 'nonlocal shard'):
            inventory.inspect(self.root)

    def test_overlap(self):
        self.header['second'] = dict(self.header[self.name])
        self.write(mapping={self.name: 'model.safetensors', 'second': 'model.safetensors'})
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            inventory.inspect(self.root)

    def test_missing_tensor(self):
        self.write(mapping={self.name: 'model.safetensors', 'absent': 'model.safetensors'})
        with self.assertRaisesRegex(ValueError, 'Missing indexed'):
            inventory.inspect(self.root)

    def test_nonfinite_json(self):
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            inventory.decode(b'{"number":NaN}')


if __name__ == '__main__':
    unittest.main()
