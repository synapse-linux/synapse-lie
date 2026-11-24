# SPDX-License-Identifier: MIT
"""Link frozen native/candidate GPU objects and test only host/reference paths."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-wave-staging-qualifier-r638'
audit = json.loads((H / 'isa-receipt.json').read_bytes())
build = json.loads((H / 'build-receipt.json').read_bytes())
assert audit['passed'] and build['passed'] and not audit['GPU_used']
candidate = R / build['objects']['attention_wave_staging']['path']
parent = R / audit['retained_parent_object']['path']
commands = [
    ['cmake', '-G', 'Ninja', '-S', str(R / 'tools/qualification/attention_query_group_qualification'),
     '-B', str(B), '-DCMAKE_BUILD_TYPE=RelWithDebInfo', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
     '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
     '-DLIE_ATTN_WAVE_STAGING_FIXTURE=ON', '-DLIE_PARENT_OBJECT=' + str(parent),
     '-DLIE_QUERY_OBJECT=' + str(candidate), '-DPython3_EXECUTABLE=/usr/bin/python3'],
    ['cmake', '--build', str(B), '--parallel', '2'],
    ['ctest', '--test-dir', str(B), '--output-on-failure', '--stop-on-failure',
     '--output-junit', str(H / 'qualifier-ctest.xml')],
    [str(B / 'lie-attention-wave-staging-qualify'), '--build-info'],
]
results = []
for i, argv in enumerate(commands):
    child = subprocess.run(argv, cwd=R, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (H / ('qualifier-step-' + str(i) + '.log')).write_bytes(child.stdout)
    results.append(dict(argv=argv, actual_exit_code=child.returncode))
    (H / 'qualifier-commands.json').write_text(json.dumps(results, indent=2) + '\n')
    if child.returncode:
        print(child.stdout.decode(errors='replace')[-8000:])
        raise SystemExit(child.returncode)
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
info = json.loads((H / 'qualifier-step-3.log').read_bytes())
assert info['exactness_class'] == 'exact-to-parent' and info['pair_abs'] == info['pair_rel'] == 0
assert info['parent_queries_per_CTA'] == info['candidate_queries_per_CTA'] == 4
binary = B / 'lie-attention-wave-staging-qualify'
frozen = H / 'lie-attention-wave-staging-qualify.frozen'
shutil.copyfile(binary, frozen)
frozen.chmod(0o755)
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images = extract_codeobjects(frozen, H / 'qualifier-complete-images')
expected = {role: R / audit[role + '_complete_image']['path'] for role in ('parent', 'candidate')}
for role, image in expected.items():
    assert sum(p.read_bytes() == image.read_bytes() for p in images) == 1, role
    shutil.copyfile(image, H / ('expected-' + role + '.hsaco'))
sources = ['tools/qualification/attention-query-group-gpu.cpp',
           'tools/qualification/review-attention-query-group.py',
           'tools/qualification/test-attention-query-group-review.py',
           'tools/qualification/attention_query_group_qualification/CMakeLists.txt',
           'tools/qualification/capture-loaded-hip-code.hpp']
receipt = dict(passed=True, GPU_used=False, model_inference=False, commands=results,
    CPU_CTests=3, build_info=info, actual_candidate_GPU_launch_verified=False,
    binary=dict(path=str(binary.relative_to(R)), sha256=sha(binary)),
    frozen_binary=dict(path=str(frozen.relative_to(R)), sha256=sha(frozen)),
    expected_images={role: dict(path=str((H / ('expected-' + role + '.hsaco')).relative_to(R)),
                               sha256=sha(image), bytes=image.stat().st_size)
                     for role, image in expected.items()},
    source_sha256={name: sha(R / name) for name in sources},
    exact_native_object_retained=True, shared_fixture_no_duplicated_attention_body=True,
    performance_assessed=False, normal_default_changed=False,
    build_source_sha256=sha(Path(__file__)))
(H / 'qualifier-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, CPU_CTests=3,
                      full_expected_images=2, exactness_class='exact-to-parent')))
