# SPDX-License-Identifier: MIT
"""Package the existing matched F32 build; no target access or admission."""
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

F = Path(__file__).resolve().parent
R = F.parents[1]
E = R / 'evidence/q2-ar-prefill-recovery-20261019'
OLD = E / 'r894-ssm-weight-stream-build-kit'
H = E / 'r897-original-f32-matched-build-kit'
LABEL = 'lie-original-f32-matched-build-20261109-r897'
OLD_LABEL = 'lie-ssm-weight-stream-build-20261108-r894'
B = E / 'r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

assert not H.exists(), 'Never overwrite a prepared kit'
live = read(F / 'fresh-build-inputs-read.json')
assert live['actual_exit_code'] == 0 and live['observation']['passed']
observed = live['observation']['observed_files']
assert len(observed) == 138 and not live['observation']['errors']
assert all(v['matched_historical_pin'] is not False for v in observed.values())
assert sha(F / 'actual-mini-predecessor.json') == 'dc423c5f42fe1bf8dc7e6c936cce989e3712998dcab0bab7b5439dd7dad14430'
old_preparation = read(OLD / 'preparation.json')
for name in ('build-controller.py', 'build-case.py', 'launch-build.py', 'drive-build.py',
             'collect-build.py', 'external-build-check.py', 'safe-extraction.py', 'owned-build-helpers.py'):
    assert sha(OLD / name) == old_preparation['source_sha256'][name], name
sys.path.insert(0, str(R / 'tools/qualification'))
import qwen_f32_stack_build as builder

assert sha(R / 'tools/qualification/qwen_f32_stack_build.py') == '2721f2c046d88c0dc215b71d755a6e6e85a37f4280ff6fd9c15d6d59036e1aa3'
assert sha(R / 'tools/qualification/qwen_f32_stack_build_review.py') == '3a43682e893766813b409beb0cbea703e9604613d492bef10afcbf14b396e900'
assert sha(B / 'strong-closure.json') == '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
strong = read(B / 'strong-closure.json')
images = [pin for name, pin in sorted(strong['artifact_hashes'].items())
          if name.startswith('review-images-server/') and name.endswith('.hsaco')]
assert len(images) == 39
fixture = read(F / 'client-relocatable-link-audit.json')
assert fixture['passed'] and fixture['all_21_project_imports_resolved']
fixture_images = [pin for pin, count in fixture['actual_image_sha256_counts'].items() for _ in range(count)]
assert len(fixture_images) == 6

capsule = {}
def add(name, path):
    assert name not in capsule and path.is_file() and not path.is_symlink()
    assert path.stat().st_size <= 4 * 1024**2
    capsule[name] = path.read_bytes()

add('loader-recipes.json', F / 'original-f32-build-recipes-full-deps-current.json')
add('client-recipe.json', F / 'numerical-client-full-deps-current.json')
add('original-f32-device-model.cpp', F / 'controls/private-device-model.cpp')
for name in ('qwen_f32_stack_gpu.c', 'qwen_f32_stack_oracle.h', 'qwen_f32_stack_build.py',
             'qwen_f32_stack_build_review.py', 'hip_codeobjects.py'):
    add('tools/qualification/' + name, R / 'tools/qualification' / name)
headers = []
for name in builder.dependencies(F / 'full-dependency-controls/MD.d', R):
    path = Path(name)
    if path.is_relative_to(R / 'include'):
        relative = path.relative_to(R).as_posix()
        assert sha(path) == strong['artifact_hashes']['workspace/' + relative], relative
        add(relative, path)
        headers.append(relative)
assert len(headers) == 23
add('LICENSE', R / 'LICENSE')
add('LICENSE.gufo', B / 'workspace/vendor-selected/LICENSE')
provenance = dict(parent_build_strong_sha256=sha(B / 'strong-closure.json'),
    parent_loader_sha256='655f501ea7dd689ffdc914dce2a1771b3912956adc2e79d22b1b28bb39babade',
    original_f32_loader_sha256=builder.PRIVATE_SHA,
    third_party_license='LICENSE.gufo', first_party_license='LICENSE',
    only_host_loader_precision_boundary_changed=True, numerical_images_recompiled=False,
    model_payload_included=False, runtime_GPU_or_quality_qualified=False, future_grant=False)
capsule['PROVENANCE.json'] = (json.dumps(provenance, indent=2) + '\n').encode()
contract = dict(schema='lie.original-f32-matched-build-input.v1',
    source_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in capsule.items()},
    external_input_sha256={name: item['sha256'] for name, item in observed.items()},
    expected_model_image_sha256=images, expected_fixture_image_sha256=fixture_images,
    actual_input_read_sha256=sha(F / 'fresh-build-inputs-read.json'),
    model_inference=False, GPU_used=False, future_grant=False)
capsule['build-inputs.json'] = (json.dumps(contract, indent=2) + '\n').encode()
manifest = {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            for name, raw in sorted(capsule.items())}
H.mkdir()
with (H / 'workspace.tar.gz').open('xb') as target, gzip.GzipFile(fileobj=target, mode='wb', mtime=0) as gz:
    with tarfile.open(fileobj=gz, mode='w|') as archive:
        for name, raw in sorted(capsule.items()):
            info = tarfile.TarInfo(name);info.size = len(raw);info.mode = 0o644;info.mtime = 0
            archive.addfile(info, io.BytesIO(raw))
(H / 'workspace-inputs.json').write_text(json.dumps(manifest, indent=2) + '\n')
for name in ('launch-build.py', 'drive-build.py', 'collect-build.py', 'external-build-check.py',
             'safe-extraction.py', 'owned-build-helpers.py'):
    source = (OLD / name).read_text().replace(OLD_LABEL, LABEL)
    if name == 'collect-build.py':
        old = 'LIMITS = dict(per_file_bytes=128 * 1024**2, uncompressed_bytes=1024**3)'
        assert source.count(old) == 1
        source = source.replace(old, 'LIMITS = dict(per_file_bytes=512 * 1024**2, uncompressed_bytes=4 * 1024**3)')
    (H / name).write_text(source)
controller = (OLD / 'build-controller.py').read_text().replace(OLD_LABEL, LABEL)
assert controller.count('synapse-lie.ssm-weight-stream-build.v1') == 1
controller = controller.replace('synapse-lie.ssm-weight-stream-build.v1', 'synapse-lie.original-f32-matched-build.v1')
node = next(n for n in ast.parse(controller).body if isinstance(n, ast.Assign) and
            any(isinstance(t, ast.Name) and t.id == 'INSTALLED' for t in n.targets))
controller = controller.replace(ast.get_source_segment(controller, node), 'INSTALLED = ' + repr(sorted(observed)))
old = "'LD_LIBRARY_PATH', 'CC', 'CXX'"
assert controller.count(old) == 1
controller = controller.replace(old, "'LD_LIBRARY_PATH', 'GCC_EXEC_PREFIX', 'COMPILER_PATH', 'LIBRARY_PATH', 'CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'CC', 'CXX'")
old = "LC_ALL='C', PYTHONDONTWRITEBYTECODE='1'"
assert controller.count(old) == 1
controller = controller.replace(old, "PATH='/usr/bin:/bin:/opt/rocm/bin:/opt/rocm/llvm/bin', LC_ALL='C', PYTHONDONTWRITEBYTECODE='1'")
(H / 'build-controller.py').write_text(controller)
case = (OLD / 'build-case.py').read_text()
assert case.count("script = root / 'workspace/build-ssm.py'") == 1
case = case.replace("script = root / 'workspace/build-ssm.py'", "script = root / 'workspace/tools/qualification/qwen_f32_stack_build.py'")
assert case.count('argv = [sys.executable, \'-B\', str(script)]') == 1
case = case.replace('argv = [sys.executable, \'-B\', str(script)]', 'argv = [sys.executable, \'-B\', str(script), str(root / \'workspace\')]')
(H / 'build-case.py').write_text(case)
review = '''# SPDX-License-Identifier: MIT
"""Review source/case custody, then call the unchanged qualified F32 reviewer."""
import hashlib,json,sys
from pathlib import Path

root=Path(sys.argv[1]).resolve();workspace=root/'workspace'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((root/'plan.json').read_bytes())
case=json.loads((root/'build-case-result.json').read_bytes())
assert type(case['actual_exit_code'])is int and case['actual_exit_code']==0
assert case['timed_out']is False and case['GPU_masked']is True
assert case['model_inference']is False and case['future_grant']is False
assert case['argv']==[sys.executable,'-B',str(workspace/'tools/qualification/qwen_f32_stack_build.py'),str(workspace)]
manifest=json.loads((root/'workspace-inputs.json').read_bytes())
for name,pin in manifest.items():
 path=workspace/name
 assert path.resolve().is_relative_to(workspace)and not path.is_symlink()
 assert path.stat().st_size==pin['bytes']and sha(path)==pin['sha256']
sys.path.insert(0,str(workspace/'tools/qualification'))
import qwen_f32_stack_build_review as reviewer
result=reviewer.review(workspace)
assert result['passed']and result['plan_sha256']==sha(root/'plan.json')
result['outer_case_sha256']=sha(root/'build-case-result.json')
result['source_manifest_sha256']=sha(root/'workspace-inputs.json')
with(root/'independent-review.json').open('x')as out:json.dump(result,out,indent=2);out.write(chr(10))
print(json.dumps(dict(passed=True,model_inference=False,GPU_used=False,future_grant=False)))
'''
(H / 'build-review.py').write_text(review)
def helper_text(source):
    return next(n.value.value for n in ast.parse(source).body if isinstance(n, ast.Assign) and
                any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets))
assert helper_text(controller) == helper_text((OLD / 'build-controller.py').read_text())
assert (H / 'owned-build-helpers.py').read_text() == helper_text(controller)
function_count = len([n for n in ast.parse(helper_text(controller)).body if isinstance(n, ast.FunctionDef)])
assert function_count == 18
record = dict(passed=True, source_capsule_members=len(manifest), exact_parent_C17_headers=len(headers),
    complete_owned_header_dependency_sha256=sha(F / 'full-dependency-controls/MD.d'),
    retained_model_images=39, retained_fixture_images=6, reused_owned_lifecycle_functions=18,
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    actual_input_read_sha256=sha(F / 'fresh-build-inputs-read.json'),
    actual_mini_predecessor_sha256=sha(F / 'actual-mini-predecessor.json'),
    source_capsule_sha256=sha(H / 'workspace.tar.gz'), source_manifest_sha256=sha(H / 'workspace-inputs.json'),
    external_files=len(observed), compiled_numerical_sources=False, actual_build=False,
    new_scope_and_freezer_controls_pending=True, scope_frozen=False, admitted=False,
    target_access_by_this_preparation=False, GPU_used=False, future_grant=False,
    source_sha256={name: sha(H / name) for name in ('build-controller.py', 'build-case.py', 'build-review.py',
        'owned-build-helpers.py', 'launch-build.py', 'drive-build.py', 'collect-build.py',
        'external-build-check.py', 'safe-extraction.py')})
(H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
