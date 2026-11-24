# SPDX-License-Identifier: MIT
"""Audit actual complete selected native and one private candidate image."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(workspace, destination):
    workspace, destination = Path(workspace), Path(destination)
    sys.path.insert(0, str(workspace / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import count_function
    contract = json.loads((workspace / 'contract.json').read_text())
    result = {}
    for role, filename, stem in (
        ('parent', 'control-vector.o', 'mul_mat_vec_q8_k_cooperative'),
        ('candidate', 'candidate.o', 'mul_mat_vec_q8_k_cu_mode'),
    ):
        images = extract_codeobjects(workspace / filename, destination / role)
        assert len(images) == 1
        image = images[0]
        notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(image)], text=True)
        (destination / role / 'notes.txt').write_text(notes)
        metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])
        kernels = metadata['amdhsa.kernels']
        assert len(kernels) == (96 if role == 'parent' else 1)
        selected = [row for row in kernels if stem in row['.name']]
        assert len(selected) == 1
        row = selected[0]
        assert row['.wavefront_size'] == 32
        assert row['.max_flat_workgroup_size'] == 64
        explicit = [arg for arg in row['.args'] if arg['.value_kind'] == 'global_buffer']
        hidden = [arg for arg in row['.args'] if arg not in explicit]
        assert len(explicit) == 3
        assert [arg['.offset'] for arg in explicit] == [0, 8, 16]
        assert [arg['.size'] for arg in explicit] == [8, 8, 8]
        assert all(arg['.value_kind'].startswith('hidden_') for arg in hidden)
        text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump',
            '--disassemble-symbols=' + row['.name'], str(image)], text=True)
        (destination / role / 'target-ISA.txt').write_text(text)
        counted = count_function(image, row['.name'], text)
        assert any(name.startswith('v_dot4') for name in counted['instructions'])
        if role == 'parent':
            assert sha(image) == contract['selected_parent_image_sha256']
            assert sha(workspace / filename) == contract['selected_parent_object_sha256']
            assert row['.group_segment_fixed_size'] == 2560
            assert counted['instructions'].get('s_barrier', 0) == 1
        else:
            assert row['.group_segment_fixed_size'] == 2560
            assert counted['instructions'].get('s_barrier',0) == 1
            assert row['.workgroup_processor_mode'] == 0
            assert row['.private_segment_fixed_size'] == 0
            assert row['.vgpr_spill_count'] == row['.sgpr_spill_count'] == 0
        result[role] = dict(image_sha256=sha(image), image_bytes=image.stat().st_size,
            metadata_kernel_count=len(kernels), target=dict(**counted, full_metadata=row),
            explicit_arguments=3, hidden_arguments=hidden)
    assert result['parent']['target']['full_metadata']['.workgroup_processor_mode'] == 1
    return dict(passed=True, GPU_used=False, selected_parent_image_exact=True,
        native_control_recompiled=False, candidate_translation_units_compiled=1,
        actual_candidate_LDS_unchanged=True, actual_candidate_barrier_unchanged=True, candidate_CU_mode=True,
        original_explicit_three_pointer_ABI=True, objects=result,
        GPU_numerics_verified=False, operator_timing=False, normal_default_changed=False)
