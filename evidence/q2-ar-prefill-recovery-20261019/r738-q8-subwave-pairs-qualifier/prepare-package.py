# SPDX-License-Identifier: MIT
"""Package only qualifier glue and exact previously compiled numerical objects."""
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

home = Path(__file__).resolve().parent
root = home.parents[2]
prior = home.parent / 'r737-q8-subwave-pairs-build'
old_run = prior / 'lie-q8-subwave-pairs-build-20261105-r737/workspace'
label = 'lie-q8-subwave-pairs-qualifier-build-20261105-r738'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
post = json.loads((prior / 'post-release-audit.json').read_text())
assert post['passed'] and not post['frozen_window_passed'] and not post['new_GPU_work']
assert json.loads((home / 'local-graph-checks.json').read_text())['passed']
assert json.loads((home / 'local-reader-thermal/result.json').read_text())['exit_code'] == 0
source = (prior / 'build-controller.py').read_text().replace('lie-q8-subwave-pairs-build-20261105-r737', label)
source = source.replace('synapse-lie.q8-subwave-pairs-masked-build.v1', 'synapse-lie.q8-subwave-pairs-qualifier-build.v1')
(home / 'build-controller.py').write_text(source)
for name in ('owned-build-helpers.py', 'helper-preservation.json', 'build-controller-base.py',
             'test-build-method.py', 'launch-build.py', 'drive-build.py', 'collect-build.py'):
    shutil.copyfile(prior / name, home / name)
(home / 'build-case.py').write_text((prior / 'build-case.py').read_text().replace('build-q8.py', 'build-qualifier.py'))
(home / 'external-build-check.py').write_text((prior / 'external-build-check.py').read_text().replace(
    'lie-q8-subwave-pairs-build-20261105-r737', label))
native, candidate = old_run / 'control-vector.o', old_run / 'candidate.o'
original_contract = json.loads((old_run / 'contract.json').read_text())
assert sha(native) == original_contract['selected_parent_object_sha256']
old_receipt = json.loads((old_run / 'build-receipt.json').read_text())
assert sha(candidate) == old_receipt['candidate_object_sha256']
images = {role: old_run / 'numerical-images' / role / 'co00.hsaco' for role in ('parent', 'candidate')}
assert all(sha(p) == post['objects'][role]['image_sha256'] for role, p in images.items())
before = subprocess.check_output(['git', 'show', 'ea0f7213e:tools/qualification/q8-k-row-pairs-gpu.cpp'], cwd=root)
current = (root / 'tools/qualification/q8-k-row-pairs-gpu.cpp').read_bytes()
anchor = b' if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;'
old_body, new_body = before.split(anchor)[1], current.split(anchor)[1]
failure_only = b'''#ifdef LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION
   // Preserve the complete first failing pair without relaxing the gate.
   if(diff(av,bv)){record(archive,records++,m,0,0,hw,hx,av,bv);std::printf("{\\"failed_numerical_case\\":%u,\\"m\\":%u,\\"record\\":%u}\\n",cases,m,records-1);}
#endif
'''
assert new_body.count(failure_only) == 1
projected = new_body.replace(failure_only, b'').replace(
    b'   auto av=get(a,blank.size()),bv=get(b,blank.size());\n   require(!diff(av,bv)',
    b'   auto av=get(a,blank.size()),bv=get(b,blank.size());require(!diff(av,bv)')
assert projected == old_body, 'Successful numerical/timing fixture changed'
graph = lambda raw: raw.split(b'static void graph_check(', 1)[1].split(b'int main(', 1)[0]
assert graph(before) == graph(current)
names = {'LICENSE', 'third_party/gufo-NOTICE', 'src/models/qwen_vector.c',
    'tools/qualification/q8_subwave_pairs_component/CMakeLists.txt',
    'tools/qualification/q8-k-row-pairs-gpu.cpp', 'tools/qualification/capture-loaded-main.cpp',
    'tools/qualification/review-q8-subwave-pairs.py','tools/qualification/test-q8-subwave-pairs-review.py',
    'tools/qualification/test-q8-subwave-pairs-graph.c','tools/qualification/test-q8-subwave-qualifier-cli.py',
    'tools/qualification/review-q8-k-row-pairs.py','tools/qualification/review-q8-fixed-k.py',
    'tools/qualification/test-q8-k-row-pairs-review.py',
    'tools/qualification/hip_codeobjects.py','tools/qualification/amdgpu_function_isa.py'}
names.update(str(p.relative_to(root)) for p in (root / 'include').rglob('*.h'))
queue = [root / name for name in ('tools/qualification/q8-k-row-pairs-gpu.cpp',
    'tools/qualification/capture-loaded-main.cpp', 'tools/qualification/test-q8-subwave-pairs-graph.c')]
seen = set()
while queue:
    path = queue.pop().resolve()
    if path in seen:
        continue
    seen.add(path)
    names.add(str(path.relative_to(root)))
    for relative in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.MULTILINE):
        options = [(path.parent / relative).resolve(), (root / 'include' / relative).resolve()]
        existing = [p for p in options if p.is_file()]
        assert existing, (str(path), relative)
        queue.append(existing[0])
package = home / 'package-inputs'
package.mkdir(exist_ok=False)
mapping = {name: root / name for name in names}
mapping.update({'native.o': native, 'candidate.o': candidate,
    'expected-parent.hsaco': images['parent'], 'expected-candidate.hsaco': images['candidate'],
    'build-qualifier.py': home / 'build-qualifier.py'})
for name, path in mapping.items():
    assert path.is_file() and not path.is_symlink()
    destination = package / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, destination)
contract = dict(objects={role: dict(path=str(path.relative_to(root)), sha256=sha(path))
    for role, path in (('parent', native), ('candidate', candidate))},
    images={role: dict(sha256=sha(path), bytes=path.stat().st_size,
        function_sha256=post['objects'][role]['code_sha256']) for role, path in images.items()},
    symbols=dict(native=post['objects']['parent']['symbol'], candidate=post['objects']['candidate']['symbol']),
    prior_post_release_qualification_sha256=sha(prior / 'post-release-audit.json'),
    numerical_objects_recompiled=False, successful_numerical_and_timing_body_exact=True,
    graph_inspection_body_exact=True, first_failed_pair_and_modules_retained=True,
    source_sha256={str(path.relative_to(root)): sha(path) for path in mapping.values()})
(package / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {str(p.relative_to(package)): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in package.rglob('*') if p.is_file()}
(home / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(home / 'workspace.tar.gz', 'w:gz') as output:
    for name, pin in sorted(inventory.items()):
        info = tarfile.TarInfo(name)
        info.size, info.mode = pin['bytes'], 0o644
        output.addfile(info, io.BytesIO((package / name).read_bytes()))
(home / 'workspace-export.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    qualifier_link_planned=True, numerical_recompile_planned=False, native_control_recompile_planned=False,
    archive_sha256=sha(home / 'workspace.tar.gz'), manifest_sha256=sha(home / 'workspace-inputs.json'),
    source_sha256=contract['source_sha256'], input_files=len(inventory)), indent=2) + '\n')
print(json.dumps(dict(passed=True, input_files=len(inventory), archive_bytes=(home / 'workspace.tar.gz').stat().st_size,
                      numerical_recompile_planned=False, GPU_used=False)))
