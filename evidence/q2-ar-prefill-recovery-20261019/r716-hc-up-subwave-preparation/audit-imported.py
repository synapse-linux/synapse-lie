# SPDX-License-Identifier: MIT
"""Link the actual selected native object; do not execute this CPU link proof."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

H = Path(__file__).resolve().parent
R = H.parents[2]
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def metadata(path):
    text = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(path)], text=True)
    return {entry['.name']: entry for entry in yaml.safe_load(
        text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}

assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
initial = read(H / 'static-audit.json')
assert initial['passed'] and not initial['selected_native_full_functions_and_metadata_exact']
build = read(H / 'kernel-build-imported.json')
assert build['passed'] and build['control_is_imported_original']
assert len(build['objects']) == 1
name, digest = next(iter(build['objects'].items()))
private_object = R / name
assert sha(private_object) == digest
image, = extract_codeobjects(private_object, H / 'private-imported-images')
md = metadata(image)
assert len(md) == 2 and all('HcSubwaveUpMixKernel' in name for name in md)
old_image = R / initial['images']['private']['path']
assert sha(old_image) == initial['images']['private']['sha256']
old_md = metadata(old_image)
for name, info in md.items():
    assert info == old_md[name]
    assert function_extent(image, name)[1:] == function_extent(old_image, name)[1:]
    assert info['.private_segment_fixed_size'] == info['.vgpr_spill_count'] == info['.sgpr_spill_count'] == 0
    assert info['.wavefront_size'] == 32 and info['.group_segment_fixed_size'] == 128
selected = R / initial['objects']['selected']['path']
assert sha(selected) == initial['objects']['selected']['sha256']
native_image = R / initial['images']['selected']['path']
assert sha(native_image) == initial['images']['selected']['sha256']
source = H / 'link-only-main.cpp'
source.write_text('''// SPDX-License-Identifier: MIT
// Link proof only. This executable is not run by the preparation script.
extern "C" const void* lie_qualify_hcu_function(unsigned, bool);
int main() { return lie_qualify_hcu_function(0, false) &&
                    lie_qualify_hcu_function(1, false) ? 0 : 1; }
''')
binary = R / 'build/hc-up-subwave-imported-r716/link-only-proof'
argv = ['/usr/bin/c++', '-std=c++20', '-O2', '-no-pie', str(source),
        str(private_object), str(selected), '-L/opt/rocm/lib', '-Wl,-rpath,/opt/rocm/lib',
        '-lamdhip64', '-o', str(binary)]
child = subprocess.run(argv, cwd=R, capture_output=True, timeout=120)
(H / 'link-only.stdout').write_bytes(child.stdout)
(H / 'link-only.stderr').write_bytes(child.stderr)
(H / 'link-only-command.json').write_text(json.dumps(dict(argv=argv, actual_exit_code=child.returncode), indent=2) + '\n')
assert child.returncode == 0, child.stderr.decode(errors='replace')
linked = extract_codeobjects(binary, H / 'link-only-images')
assert len(linked) == 2
assert sorted(sha(path) for path in linked) == sorted([sha(native_image), sha(image)])
active = read(H.parent / 'r715-attention-qk-tagged-model256k/window-plan.json')
for field in ('source_sha256', 'analysis_source_sha256'):
    for name, digest in active[field].items():
        assert sha(R / name) == digest, name
record = dict(passed=True, CPU_only=True, GPU_used=False, linked_executable_executed=False,
    actual_selected_native_object_imported=True, full_native_image_exact=True,
    initial_standalone_native_function_mismatch_retained=True,
    candidate_full_functions_and_metadata_unchanged=True, actual_host_link_exit=child.returncode,
    images=dict(native=dict(path=str(native_image.relative_to(R)), sha256=sha(native_image)),
                candidate=dict(path=str(image.relative_to(R)), sha256=sha(image))),
    selected_object=dict(path=str(selected.relative_to(R)), sha256=sha(selected)),
    private_object=dict(path=str(private_object.relative_to(R)), sha256=sha(private_object)),
    link_binary=dict(path=str(binary.relative_to(R)), sha256=sha(binary)),
    two_complete_images_in_actual_link=True, current_R715_frozen_sources_unchanged=True,
    enqueue_argument_interception_tested=False, actual_GPU_launch_verified=False,
    GPU_numerics_verified=False, performance_assessed=False, model_caller_connected=False,
    normal_default_changed=False, future_grant=False)
(H / 'imported-control-audit.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
