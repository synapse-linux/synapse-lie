# SPDX-License-Identifier: MIT
"""Isolate the selected SSM operator; change only three weight-load callees."""
import hashlib
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ssm_stream_isolation', Q / 'ssm-cu-mode-compose.py')
isolation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isolation)
RENAMES = (
    ('ssm-cu-mode', 'ssm-weight-stream'),
    ('DenseF16SsmCuModeKernel', 'DenseF16SsmWeightStreamKernel'),
    ('lie_qualify_ssm_cu_mode', 'lie_qualify_ssm_weight_stream'),
    ('SsmCuModeBoundaryKernel', 'SsmWeightStreamBoundaryKernel'),
)
LOADS = (
    ('lie_ssm_q8_buffer_scale(q8_resource,offset)',
     'lie_ssm_weight_stream_scale<2>(q8_resource,offset)'),
    ('lie_ssm_q8_buffer_codes(q8_resource,offset+2)',
     'lie_ssm_weight_stream_codes<2>(q8_resource,offset+2)'),
    ('lie_ssm_q8_buffer_codes(q8_resource,offset+18)',
     'lie_ssm_weight_stream_codes<2>(q8_resource,offset+18)'),
)
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def compose(*raw):
    original, inherited = isolation.compose(*raw)
    files = {}
    for name, content in original.items():
        text = content.decode()
        new_name = name
        for old, new in RENAMES:
            if new in text or new in new_name:
                raise ValueError('Private SSM name collision: ' + new)
            text = text.replace(old, new)
            new_name = new_name.replace(old, new)
        reverse = text
        for old, new in reversed(RENAMES):
            reverse = reverse.replace(new, old)
        if reverse.encode() != content:
            raise ValueError('Private SSM isolation is not reversible')
        if name == 'ssm-cu-mode-body.inc':
            baseline = text
            for old, new in LOADS:
                if text.count(old) != 1 or new in text:
                    raise ValueError('Selected raw-buffer load anchor changed: ' + old)
                text = text.replace(old, new, 1)
            reverse_body = text
            for old, new in reversed(LOADS):
                reverse_body = reverse_body.replace(new, old, 1)
            if reverse_body != baseline:
                raise ValueError('Weight policy changed other numerical source')
            native_body_sha = sha(baseline.encode())
        files[new_name] = text.encode()
    return files, dict(
        schema='synapse-lie.ssm-weight-stream-source.v1',
        source_axis='original Q8 weight raw-buffer cache policy: aux0 to aux2',
        native_body_sha256=native_body_sha,
        selected_geometry=dict(BM=256, BN=128, BK=2, WM=8, WN=1, threads=256),
        reached_shape=dict(features=16384, K=2560, tokens=2048, channels=10240, taps=4),
        cache_policy=dict(native=0, candidate=2, changed_bit='SLC', GLC=0, DLC=0),
        reversible_weight_load_edits=3,
        numerical_values_or_order_changed=False,
        resource_or_address_or_load_width_changed=False,
        WMMA_or_barriers_or_geometry_changed=False,
        original_two_launch_entry_preserved=True,
        native_input_and_convolution_staging_preserved=True,
        quantization_or_persistent_mirror_changed=False,
        normal_default_changed=False, HIP_compiled=False,
        launch_verified=False, GPU_tested=False, performance_measured=False,
        inherited_source_isolation=inherited,
        generated_sha256={name: sha(content) for name, content in files.items()})


if __name__ == '__main__':
    import sys
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    files, proof = compose(*isolation.inputs())
    files['composition.json'] = (json.dumps(proof, indent=2) + '\n').encode()
    # A CMake reconfigure may reuse identical generated files, but must never
    # overwrite a different frozen source/entry/record in the same directory.
    for name, raw in files.items():
        target = output / name
        if target.exists() and (target.is_symlink() or target.read_bytes() != raw):
            raise ValueError('Existing generated SSM source differs: ' + name)
    for name, raw in files.items():
        target = output / name
        if not target.exists():
            with target.open('xb') as stream:
                stream.write(raw)
    print(json.dumps(dict(source_composed=True, numerical_GPU_qualified=False,
                         normal_default_changed=False)))
