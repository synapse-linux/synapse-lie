# SPDX-License-Identifier: MIT
"""Link retained host objects relocatably; never build/run a target client."""
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
LABEL = 'lie-q8-weight-hint-normal-build-20261108-r886'
BASE = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry' / LABEL
REMOTE = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / LABEL / 'workspace'
WORK = BASE / 'workspace'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
assert sha(BASE / 'strong-closure.json') == '25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
inventory = read(BASE / 'strong-closure.json')['artifact_hashes']
delivery = read(HOME / 'full-dependency-current-delivery.json')
for name, pin in delivery['current_recipe_sha256'].items():
    assert sha(HOME / name) == pin
client = read(HOME / 'numerical-client-full-deps-current.json')
obj = HOME / client['compiled_C17_object_relative_path']
assert obj.resolve().is_relative_to(HOME.resolve()) and obj.is_file() and not obj.is_symlink()
assert sha(obj) == client['compiled_C17_object_sha256'] == delivery['current_local_C17_object_sha256']
archives = []
pins = {str(obj.relative_to(ROOT)): sha(obj)}
for row in client['checked_retained_archives']:
    relative = Path(row['retained_input']).relative_to(REMOTE)
    path = WORK / relative
    assert sha(path) == row['sha256'] == inventory['workspace/' + str(relative)]
    archives.append(path)
    pins[str(path.relative_to(ROOT))] = row['sha256']
assert len(archives) == 4 and len(set(archives)) == 4
out = HOME / 'client-relocatable-link-controls'
out.mkdir(exist_ok=False)
journal = []


def run(name, argv):
    with (out / (name + '.stdout')).open('xb') as so, (out / (name + '.stderr')).open('xb') as se:
        result = subprocess.run([str(x) for x in argv], stdout=so, stderr=se, timeout=120)
    journal.append(dict(name=name, argv=[str(x) for x in argv], actual_exit_code=result.returncode))
    (out / 'commands.json').write_text(json.dumps(journal, indent=2) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)
    return (out / (name + '.stdout')).read_text()


version = run('linker-version', ['/usr/bin/ld', '--version']).splitlines()[0]
linked = out / 'client-with-retained-owners.o'
run('relocatable-link', ['/usr/bin/ld', '-r', '-o', linked, obj,
                         '--start-group', *archives, '--end-group'])
undefined = run('remaining-imports', ['/usr/bin/nm', '-u', linked])
imports = sorted({line.split()[-1] for line in undefined.splitlines() if line.split()})
required = set(client['required_project_symbols'])
assert len(required) == 21 and not (required & set(imports))
header = run('host-ELF-header', ['/usr/bin/readelf', '-h', linked])
assert 'REL (Relocatable file)' in header and 'Advanced Micro Devices X86-64' in header
sys.path.insert(0, str(ROOT / 'tools/qualification'))
import hip_codeobjects
images = hip_codeobjects.extract_codeobjects(linked, out / 'images')
actual = Counter(sha(p) for p in images)
expected = Counter(pin for name, pin in inventory.items()
                   if name.startswith('review-images-server/') and name.endswith('.hsaco'))
assert sum(expected.values()) == 39
assert not (actual - expected), 'Relocatable link contains an unqualified numerical image'
small = '1acb5529dff7e68dd40462a25fbc4dbf32b2fb8a3530892752f165f6c879768c'
assert actual[small] == 1, 'Actual retained SmallGemm image must be included exactly once'
for name, pin in pins.items():
    assert sha(ROOT / name) == pin
record = dict(schema='lie.original-F32-client-relocatable-link-audit.v1', passed=True,
    at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=sha(Path(__file__)), helper_sha256=sha(Path(hip_codeobjects.__file__)),
    current_client_recipe_sha256=sha(HOME / 'numerical-client-full-deps-current.json'),
    retained_build_strong_sha256=sha(BASE / 'strong-closure.json'), input_sha256=pins,
    linker_version=version, commands=journal, relocatable_object_sha256=sha(linked),
    required_shared_C17_symbols=len(required), all_21_project_imports_resolved=True,
    remaining_link_imports=imports, remaining_project_imports=[s for s in imports if s.startswith('lie_')],
    actual_embedded_images=len(images), actual_image_sha256_counts=dict(sorted(actual.items())),
    actual_images_subset_of_qualified_server=True, required_small_F32_image_present=True,
    actual_CPP_loader_compiled=False, actual_client_executable_linked=False,
    actual_target_dependency_closure=False, actual_device_or_dynamic_library_load=False,
    actual_private_loader_dispatch_verified=False, numerical_GPU_sources_compiled=False,
    GPU_used=False, original_model_payload_read=False, current_suite_or_server_changed=False,
    numerical_or_quality_or_performance_qualified=False, future_grant=False)
with (HOME / 'client-relocatable-link-audit.json').open('x') as target:
    json.dump(record, target, indent=2)
    target.write('\n')
print(json.dumps(dict(passed=True, required_C17_imports_resolved=len(required),
    remaining_project_imports=len(record['remaining_project_imports']), actual_images=len(images),
    actual_client_executable_linked=False, GPU_used=False)))
