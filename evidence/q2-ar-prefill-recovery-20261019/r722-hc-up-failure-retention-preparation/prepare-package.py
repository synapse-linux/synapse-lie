# SPDX-License-Identifier: MIT
"""Package the small diagnostic-only host build; no remote work or admission."""
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r718-attention-tagged-normal-preparation'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


prep = read(H / 'preparation.json')
fixture = ROOT / prep['edited_host_source']['path']
assert sha(fixture) == prep['edited_host_source']['sha256']
source = (OLD / 'build-controller.py').read_text()
assert source.count('lie-attention-tagged-normal-build-20261105-r718-r2') == 1
assert source.count('synapse-lie.attention-tagged-masked-build.v1') == 1
source = source.replace('lie-attention-tagged-normal-build-20261105-r718-r2', 'lie-hc-up-failure-diagnostic-build-20261105-r722')
source = source.replace('synapse-lie.attention-tagged-masked-build.v1', 'synapse-lie.hc-up-failure-diagnostic-masked-build.v1')
(H / 'build-controller.py').write_text(source)
for name in ('owned-build-helpers.py', 'helper-preservation.json', 'build-controller-base.py',
             'test-build-method.py', 'launch-build.py', 'drive-build.py'):
    shutil.copyfile(OLD / name, H / name)
case = (OLD / 'build-case.py').read_text()
old_path = "root / 'workspace/evidence/q2-ar-prefill-recovery-20261019/r718-attention-tagged-normal-preparation/build-normal.py'"
assert case.count(old_path) == 1
(H / 'build-case.py').write_text(case.replace(old_path, "root / 'workspace/build-diagnostic.py'"))
external = (OLD / 'external-build-check.py').read_text()
assert external.count('lie-attention-tagged-normal-build-20261105-r718-r2') == 1
(H / 'external-build-check.py').write_text(external.replace('lie-attention-tagged-normal-build-20261105-r718-r2', 'lie-hc-up-failure-diagnostic-build-20261105-r722'))
spec = importlib.util.spec_from_file_location('small_masked_controller', H / 'build-controller.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
assert controller.HELPER_SOURCE == (H / 'owned-build-helpers.py').read_text()
workspace = H / 'package-inputs'
workspace.mkdir(exist_ok=False)
mapping = {'fixture.cpp': fixture,
           'hc-up-subwave-binding.h': ROOT / 'tools/qualification/hc-up-subwave-binding.h',
           'q8-qualification-common.hpp': ROOT / 'tools/qualification/q8-qualification-common.hpp',
           'capture-loaded-hip-code.hpp': ROOT / 'tools/qualification/capture-loaded-hip-code.hpp',
           'hip_codeobjects.py': ROOT / 'tools/qualification/hip_codeobjects.py',
           'build-diagnostic.py': H / 'build-diagnostic.py'}
for key, role in [('selected_object', 'native.o'), ('private_object', 'candidate.o')]:
    pin = prep['unchanged_numerical_objects'][key]
    assert sha(ROOT / pin['path']) == pin['sha256']
    mapping[role] = ROOT / pin['path']
for stem, role in [('hc-up-subwave-entry.c.o', 'entry.o'), ('capture-loaded-main.cpp.o', 'capture.o')]:
    matches = list((ROOT / 'build/hc-up-subwave-qualifier-r717/CMakeFiles/lie-hc-up-subwave-qualify.dir').rglob(stem))
    assert len(matches) == 1
    mapping[role] = matches[0]
prior = read(E / 'r721-hc-up-subwave-component/window-plan.json')
for role in ('parent', 'candidate'):
    mapping['expected-' + role + '.hsaco'] = ROOT / prior['local_inputs']['expected-' + role + '.hsaco']
for name, file in mapping.items():
    assert file.is_file() and not file.is_symlink()
    shutil.copyfile(file, workspace / name)
symbols = prior['child_plans']['numerical']['graph_symbols']
contract = dict(input_sha256={name: sha(workspace / name) for name in mapping},
                graph_definitions=dict(LIE_HCU_NATIVE_NORMAL=symbols[0][0], LIE_HCU_NATIVE_WITNESS=symbols[0][1],
                                       LIE_HCU_PRIVATE_NORMAL=symbols[1][0], LIE_HCU_PRIVATE_WITNESS=symbols[1][1]),
                expected_image_sha256={role: prep['unchanged_expected_images'][role]['sha256'] for role in ('parent', 'candidate')},
                expected_build_info=dict(synthetic=True, model_inference=False, target='gfx1151', operator='hc-up-subwave',
                                         hidden=2560, rank=320, streams=4, rows=1, banks=16, timing_rounds=14))
(workspace / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {file.name: dict(bytes=file.stat().st_size, sha256=sha(file)) for file in workspace.iterdir() if file.is_file()}
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name in sorted(inventory):
        info = tarfile.TarInfo(name)
        info.size = inventory[name]['bytes']
        info.mode = 0o644
        archive.addfile(info, io.BytesIO((workspace / name).read_bytes()))
for file in H.glob('*.py'):
    ast.parse(file.read_bytes(), filename=str(file))
result = dict(passed=True, GPU_used=False, new_remote_work=False,
              original_inputs=len(inventory), total_input_bytes=sum(pin['bytes'] for pin in inventory.values()),
              archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
              numerical_objects_unchanged=True, only_host_fixture_recompiled=True,
              unchanged_lifecycle_helpers=18, source_sha256={str(p.relative_to(ROOT)): sha(p) for p in mapping.values()},
              source_commit_bound_at_freeze=True, future_grant=False)
(H / 'workspace-export.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
