# SPDX-License-Identifier: MIT
"""CPU checker fixtures; synthetic CU records are never device evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('images', Path(__file__).with_name('q8-generic-cu-images.py'))
images = importlib.util.module_from_spec(spec)
spec.loader.exec_module(images)


def notes(symbol=images.NATIVE_SYMBOL, mode=1):
    rows = ['amdhsa.kernels:', '  - .args:']
    for at, size, kind in zip([0, 8, 16, 24, 32, 36, 40, 44],
                              [8, 8, 8, 8, 4, 4, 4, 4],
                              ['global_buffer'] * 4 + ['by_value'] * 4):
        rows.extend([f'      - .offset: {at}', f'        .size: {size}',
                     f'        .value_kind: {kind}'])
    fields = {'.group_segment_fixed_size': 0, '.kernarg_segment_align': 8,
              '.kernarg_segment_size': 48, '.max_flat_workgroup_size': 32,
              '.private_segment_fixed_size': 0, '.sgpr_count': 12, '.sgpr_spill_count': 0,
              '.uniform_work_group_size': 1, '.vgpr_count': 14, '.vgpr_spill_count': 0,
              '.wavefront_size': 32, '.workgroup_processor_mode': mode,
              '.uses_dynamic_stack': 'false', '.name': symbol, '.symbol': symbol + '.kd'}
    rows.extend(f'    {key}: {value}' for key, value in fields.items())
    rows.extend(['amdhsa.target: amdgcn-amd-amdhsa--gfx1151', 'amdhsa.version:', '  - 1', '  - 2'])
    return '\n'.join(rows) + '\n'


def records():
    descriptor = bytearray(64)
    struct.pack_into('<I', descriptor, 8, 48)
    struct.pack_into('<q', descriptor, 16, 0x1000)
    struct.pack_into('<I', descriptor, 48, (1 << 29) | 0xAF0001)
    native = dict(_function=b'CPU-only instruction fixture', _descriptor=bytes(descriptor),
                  metadata=images.metadata(notes(), images.NATIVE_SYMBOL, 1))
    sentinel = copy.deepcopy(native)
    sentinel['metadata'] = images.metadata(notes(images.PRIVATE_SYMBOL), images.PRIVATE_SYMBOL, 1)
    struct.pack_into('<q', descriptor, 16, -0x1000)
    sentinel['_descriptor'] = bytes(descriptor)
    candidate = copy.deepcopy(sentinel)
    struct.pack_into('<I', descriptor, 48, 0xAF0001)
    candidate['_descriptor'] = bytes(descriptor)
    candidate['metadata'] = images.metadata(notes(images.PRIVATE_SYMBOL, 0), images.PRIVATE_SYMBOL, 0)
    return native, sentinel, candidate


class ImageContracts(unittest.TestCase):
    def test_object_image_binding_refuses_changed_missing_and_extra_images(self):
        helper = importlib.util.spec_from_file_location(
            'elf_fixture', Path(__file__).with_name('test-amdgpu-function-isa.py'))
        fixture = importlib.util.module_from_spec(helper)
        helper.loader.exec_module(fixture)
        with tempfile.TemporaryDirectory(prefix='q8-binding-cpu-') as temp:
            root = Path(temp)
            image, _, _, _ = fixture.descriptor_fixture(root)
            payload = image.read_bytes()
            target = root / 'synthetic-object-container.bin'
            raw = b'CPU fixture, not a compiler object\0' + payload
            target.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(images.bind_object(target, image, digest)['object_sha256'], digest)
            for bad in [b'no GPU image', raw + payload, b'changed host bytes\0' + payload]:
                target.write_bytes(bad)
                with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                    images.bind_object(target, image, digest)
            target.write_bytes(raw + payload)
            with self.assertRaises(ValueError):
                images.bind_object(target, image)
            target.write_bytes(b'no GPU image')
            with self.assertRaises(ValueError):
                images.bind_object(target, image)
            target.write_bytes(raw)
            with self.assertRaises(ValueError):
                images.bind_object(target, image, '0' * 64)

    def test_complete_metadata_and_renamed_single_kernel(self):
        native, sentinel, candidate = records()
        self.assertEqual(native['metadata']['normalized'], sentinel['metadata']['normalized'])
        out = images.compare_records(native, sentinel, candidate)
        self.assertTrue(out['extraction_instruction_bytes_exact'])
        self.assertFalse(out['GPU_used'])
        self.assertFalse(out['numerical_parity_verified'])
        self.assertTrue(out['client_link_not_inspected'])

    def test_reject_metadata_mutants(self):
        original = notes()
        cases = [original.replace('amdhsa.kernels:', 'other:'),
                 original.replace('gfx1151', 'gfx1100'),
                 original + 'amdhsa.target: amdgcn-amd-amdhsa--gfx1151\n',
                 original.replace('.workgroup_processor_mode: 1', '.workgroup_processor_mode: 0'),
                 original.replace('.workgroup_processor_mode: 1', '.workgroup_processor_mode: true'),
                 original.replace('.kernarg_segment_size: 48', '.kernarg_segment_size: 56'),
                 original.replace('.kernarg_segment_align: 8', '.kernarg_segment_align: 4'),
                 original.replace('.offset: 44', '.offset: 48'),
                 original.replace('.size: 4', '.size: 8', 1),
                 original.replace('.value_kind: by_value', '.value_kind: hidden_pointer', 1),
                 original.replace('.wavefront_size: 32', '.wavefront_size: 64'),
                 original.replace('.max_flat_workgroup_size: 32', '.max_flat_workgroup_size: 256'),
                 original.replace('.uniform_work_group_size: 1', '.uniform_work_group_size: 0'),
                 original.replace('.uses_dynamic_stack: false', '.uses_dynamic_stack: true'),
                 original.replace('.vgpr_count: 14', '.vgpr_count: 0'),
                 original.replace('.sgpr_count: 12', '.sgpr_count: 129'),
                 original.replace('.sgpr_count: 12', '.sgpr_count: 12\n    .sgpr_count: 12'),
                 original.replace('.symbol: ' + images.NATIVE_SYMBOL, '.symbol: missing'),
                 original.replace('    .name:', '    .different_name:'),
                 original.replace('amdhsa.target:', '\n' + original.split('amdhsa.target:')[0] + 'amdhsa.target:')]
        cases.extend(original.replace(key + ': 0', key + ': 1') for key in
                     ['.group_segment_fixed_size', '.private_segment_fixed_size',
                      '.sgpr_spill_count', '.vgpr_spill_count'])
        for bad in cases:
            with self.subTest(text=bad[-350:]), self.assertRaises(ValueError):
                images.metadata(bad, images.NATIVE_SYMBOL, 1)

    def test_full_metadata_comparison_retains_unlisted_fields(self):
        for old, new in [('.sgpr_count: 12', '.sgpr_count: 13'),
                         ('.vgpr_count: 14', '.vgpr_count: 15')]:
            native, sentinel, candidate = records()
            sentinel['metadata'] = images.metadata(notes(images.PRIVATE_SYMBOL).replace(old, new),
                                                   images.PRIVATE_SYMBOL, 1)
            with self.subTest(field=old), self.assertRaises(ValueError):
                images.compare_records(native, sentinel, candidate)
        native, sentinel, candidate = records()
        augmented = notes(images.PRIVATE_SYMBOL).replace('    .name:', '    .actual_access: read_only\n    .name:')
        sentinel['metadata'] = images.metadata(augmented, images.PRIVATE_SYMBOL, 1)
        with self.assertRaises(ValueError):
            images.compare_records(native, sentinel, candidate)

    def test_all_non_address_descriptor_bytes_and_wrong_modes_refused(self):
        for role in [1, 2]:
            for at in [i for i in range(64) if not 16 <= i < 24]:
                rows = list(records())
                changed = bytearray(rows[role]['_descriptor'])
                changed[at] ^= 1
                rows[role]['_descriptor'] = bytes(changed)
                with self.subTest(role=role, byte=at), self.assertRaises(ValueError):
                    images.compare_records(*rows)
        rows = list(records())
        rows[1]['_descriptor'] = rows[2]['_descriptor']
        with self.assertRaises(ValueError):
            images.compare_records(*rows)
        rows = list(records())
        rows[2]['metadata']['fields']['.workgroup_processor_mode'] = 1
        with self.assertRaises(ValueError):
            images.compare_records(*rows)

    def test_changed_WGP_machine_bytes_refused(self):
        native, sentinel, candidate = records()
        sentinel['_function'] += b'changed'
        with self.assertRaises(ValueError):
            images.compare_records(native, sentinel, candidate)
        with self.assertRaises(ValueError):
            images.normalized_descriptor(b'not64bytes')


def actual_control(path, object_path=None):
    """Read the actual retained native image, not a newly compiled sentinel."""
    row = images.inspect_image(path, images.NATIVE_SYMBOL, 1)
    assert row['image_sha256'] == images.NATIVE_IMAGE_SHA256
    assert row['ISA']['byte_size'] == 464 and row['ISA']['instruction_packets'] == 82
    assert row['metadata']['kernel_count'] == 96
    raw = Path(path).read_bytes()
    # Exercise all eight encoded address bytes through the actual ELF reader;
    # every wrong entry must fail before normalization could hide it.
    where = raw.find(row['_descriptor'])
    assert where >= 0 and raw.count(row['_descriptor']) == 1
    from amdgpu_function_isa import kernel_descriptor
    with tempfile.TemporaryDirectory(prefix='q8-descriptor-cpu-') as temp:
        target = Path(temp) / 'mutated-not-executable.hsaco'
        for at in range(16, 24):
            bad = bytearray(raw)
            bad[where + at] ^= 1
            target.write_bytes(bad)
            try:
                kernel_descriptor(target, images.NATIVE_SYMBOL)
            except ValueError:
                pass
            else:
                raise AssertionError('Accepted wrong actual descriptor entry')
    binding = images.bind_object(object_path, path, images.NATIVE_OBJECT_SHA256) if object_path else None
    return dict(native_image_sha256=row['image_sha256'], selected_control_bytes_unchanged=True,
                native_function_bytes=row['ISA']['byte_size'],
                native_instruction_packets=row['ISA']['instruction_packets'],
                actual_descriptor_entry_mutants_refused=8, GPU_used=False,
                native_object_binding=binding,
                actual_new_WGP_or_CU_compile=False, extraction_neutrality_verified=False)


if __name__ == '__main__':
    if len(sys.argv) not in (1, 2, 3):
        raise SystemExit('Expected optional retained image and original object paths')
    control = actual_control(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None) if len(sys.argv) > 1 else None
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ImageContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(json.dumps(dict(passed=True, synthetic_checker_test_methods=result.testsRun,
                              metadata_mutants=24, descriptor_byte_mutants=112,
                              actual_retained_native_control=control,
                              GPU_used=False, new_HIP_compile=False)))
    raise SystemExit(0 if result.wasSuccessful() else 1)
