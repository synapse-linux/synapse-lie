# SPDX-License-Identifier: MIT
"""Inspect retained LIE code objects only; no compilation or device execution."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
BUILD = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886'
TOOL = Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
TOOL_SHA = 'ebd5d9961ac9170a7c76fa11ecf4bea105b7116b9e8e3c108ad64ca0b8a9c92d'
STRONG_SHA = '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
IMAGE_SHA = '1acb5529dff7e68dd40462a25fbc4dbf32b2fb8a3530892752f165f6c879768c'


def sha(path):
    assert path.stat().st_size < 128 * 1024**2
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = HOME / 'retained-small-f32-isa-controls-complete'
    out.mkdir(exist_ok=False)
    record = dict(passed=False, source_sha256=sha(Path(__file__)), commands=[],
                  original_model_read=False, GPU_or_model_run=False,
                  compiler_run=False, private_loader_selected=False,
                  numerics_or_quality_or_performance_qualified=False,
                  live_suite_changed=False, future_grant=False)
    try:
        assert sha(TOOL) == TOOL_SHA
        # Use an already cached pure-Python distribution, without installation
        # or copying any package into the repository/system environment.
        import yaml
        package_root = Path('/home/paperboy/.cache/uv/archive-v0/1TwIb9YzZkRDTctG')
        assert Path(yaml.__file__).resolve().parent == package_root / 'yaml'
        assert yaml.__version__ == '6.0.3' and yaml.__with_libyaml__ is False
        package_files = sorted((package_root / 'yaml').glob('*.py'))
        assert 10 <= len(package_files) <= 30
        assert sum(p.stat().st_size for p in package_files) < 1024**2
        package_pins = {str(p.relative_to(package_root)): sha(p) for p in package_files}
        record['existing_PyYAML'] = dict(root=str(package_root), version=yaml.__version__,
                                        source_sha256=package_pins, C_extension_loaded=False,
                                        dependency_installed=False)
        assert sha(BUILD / 'strong-closure.json') == STRONG_SHA
        strong = json.loads((BUILD / 'strong-closure.json').read_bytes())
        image = BUILD / 'review-images-server/co00.hsaco'
        source = BUILD / 'workspace/kernels/hip/qwen_flash/small.hip'
        for path in (image, source):
            assert sha(path) == strong['artifact_hashes'][str(path.relative_to(BUILD))]
        assert sha(image) == IMAGE_SHA
        header = image.read_bytes()[:64]
        assert header[:6] == b'\x7fELF\x02\x01'
        assert struct.unpack_from('<H', header, 18)[0] == 224  # EM_AMDGPU
        assert 'kF32=0,kF16=1' in source.read_text()
        record.update(strong_sha256=STRONG_SHA, image_sha256=IMAGE_SHA,
                      source_contract_sha256=sha(source), audit_tool_sha256=TOOL_SHA)
        record['tools'] = {name: dict(path=str(Path(shutil.which(name)).resolve()),
                                    sha256=sha(Path(shutil.which(name))))
                           for name in ('llvm-objdump', 'llvm-readelf', 'objcopy', 'c++filt')}
        for name, extra in [('selected-F32', ['--keys', 'WeightTypeE0']),
                            ('aggregate', [])]:
            # The hash-authenticated input is already one EM_AMDGPU code object.
            # The stock fatbin carver's failed objcopy path unlinks an absent
            # temporary file. Bypass only extraction, retaining the stock main
            # metadata/opcode/invariant gates in an isolated interpreter.
            entry = ('import importlib.util; '
                     's=importlib.util.spec_from_file_location("direct_hsaco",' + repr(str(TOOL)) + '); '
                     'm=importlib.util.module_from_spec(s); s.loader.exec_module(m); '
                     'm.carve_fatbin=lambda path,outdir:[path]; m.main()')
            argv = [sys.executable, '-B', '-c', entry, '--target', str(image), *extra]
            with (out / (name + '.stdout')).open('xb') as stdout, (out / (name + '.stderr')).open('xb') as stderr:
                result = subprocess.run(argv, stdout=stdout, stderr=stderr, timeout=30)
            record['commands'].append(dict(name=name, argv=argv, actual_exit_code=result.returncode))
            assert result.returncode == 0, name
        spec = importlib.util.spec_from_file_location('retained_ISA_audit', TOOL)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        md = audit.metadata([str(image)])
        selected = [row for row in md if 'WeightTypeE0' in row['.name']]
        assert len(selected) == 9
        counts, totals = audit.scan_isa([str(image)], ['WeightTypeE0', 'WeightTypeE1'])
        assert totals['WeightTypeE0'] > 0 and totals['WeightTypeE1'] > 0
        related = lambda c: {k: v for k, v in c.items() if any(s in k for s in ('f16', 'bf16', 'fp8'))}
        f32, f16 = counts['WeightTypeE0'], counts['WeightTypeE1']
        assert not related(f32), related(f32)
        assert related(f16), 'Positive F16-storage branch did not discriminate'
        assert any(k.startswith('v_') for k in f32)
        assert sum(v for k, v in f32.items() if k.startswith(('v_fma', 'v_dual_fma', 'v_dual_fmac', 'v_add_f'))) > 0
        record.update(F32_metadata_variants=len(selected),
                      F32_instructions=totals['WeightTypeE0'],
                      F32_opcode_counts=dict(sorted(f32.items())),
                      F16_storage_positive_control_instructions=totals['WeightTypeE1'],
                      F32_reduced_precision_related_opcodes=related(f32),
                      F16_storage_related_opcodes=related(f16))
        fields = ('.wavefront_size', '.vgpr_count', '.sgpr_count',
                  '.max_flat_workgroup_size', '.group_segment_fixed_size',
                  '.private_segment_fixed_size', '.sgpr_spill_count', '.vgpr_spill_count')
        record['F32_static_metadata_histograms'] = {
            key: dict(collections.Counter(str(row.get(key)) for row in selected)) for key in fields}
        record['max_workgroup_metadata_is_not_actual_launch_geometry'] = True
        record['original_F32_weight_and_activation_GPU_arrays_not_tested'] = True
        record['large_prefill_rocBLAS_path_not_audited_by_this_image'] = True
        record['future_matched_client_loaded_images_still_required'] = True
        record['direct_code_object_input_adapter_only'] = True
        record['original_tool_source_or_invariant_gates_changed'] = False
        record['initial_tool_extraction_error_preserved'] = True
        record['missing_YAML_metadata_refusal_preserved'] = True
        assert sha(TOOL) == TOOL_SHA and sha(image) == IMAGE_SHA
        assert all(sha(package_root / name) == pin for name, pin in package_pins.items())
        record['passed'] = True
    except BaseException as error:
        record['error'] = repr(error)
    with (HOME / 'retained-small-f32-isa-audit-complete.json').open('x') as target:
        json.dump(record, target, indent=2)
        target.write('\n')
    print(json.dumps({k: record[k] for k in ('passed', 'commands', 'error', 'F32_metadata_variants', 'F32_instructions') if k in record}))
    return 0 if record['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
