# SPDX-License-Identifier: MIT
"""Package the scoped compiler-order correction and exact native comparator."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r722-hc-up-failure-retention-preparation'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


prior = read(OLD / 'masked-build-plan.json')
verification = read(OLD / 'local-build-verification.json')
assert verification['passed'] and verification['numerical_objects_unchanged']
w = OLD / prior['label'] / 'workspace'
composition = read(H / 'composed/composition.json')
assert composition['passed'] and composition['source_reversible'] and composition['original_injection_suffix_unchanged']
assert '#pragma clang fp reassociate(off)' in (H / 'composed/hc-up-subwave-candidate.inc').read_text()
controller = (OLD / 'build-controller.py').read_text()
controller = controller.replace('lie-hc-up-failure-diagnostic-build-20261105-r722', 'lie-hc-up-ordered-intrinsics-build-20261105-r725')
controller = controller.replace('synapse-lie.hc-up-failure-diagnostic-masked-build.v1', 'synapse-lie.hc-up-ordered-chains-masked-build.v1')
node = next(node for node in ast.parse(controller).body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'INSTALLED' for target in node.targets))
installed = ast.literal_eval(node.value)
installed.append('/opt/rocm/llvm/bin/llvm-objdump')
lines = controller.splitlines(True)
lines[node.lineno - 1:node.end_lineno] = ['INSTALLED = ' + repr(installed) + '\n']
(H / 'build-controller.py').write_text(''.join(lines))
for name in ('owned-build-helpers.py', 'helper-preservation.json', 'build-controller-base.py',
             'test-build-method.py', 'launch-build.py', 'drive-build.py'):
    shutil.copyfile(OLD / name, H / name)
case = (OLD / 'build-case.py').read_text()
assert case.count('build-diagnostic.py') == 1
(H / 'build-case.py').write_text(case.replace('build-diagnostic.py', 'build-ordered.py'))
(H / 'external-build-check.py').write_text((OLD / 'external-build-check.py').read_text().replace(
    'lie-hc-up-failure-diagnostic-build-20261105-r722', 'lie-hc-up-ordered-intrinsics-build-20261105-r725'))
package = H / 'package-inputs'
package.mkdir(exist_ok=False)
mapping = {name: w / name for name in ('fixture.o', 'entry.o', 'capture.o', 'native.o')}
mapping.update({'probe.hip': ROOT / 'tools/qualification/hc-up-subwave-probe.hip',
                'scalar.hpp': ROOT / 'kernels/hip/qwen_flash/scalar.hpp',
                'hc-up-subwave-map.h': ROOT / 'tools/qualification/hc-up-subwave-map.h',
                'hc-up-subwave-candidate.inc': H / 'composed/hc-up-subwave-candidate.inc',
                'hc-up-scalar-parent.inc': H / 'composed/hc-up-scalar-parent.inc',
                'hip_codeobjects.py': ROOT / 'tools/qualification/hip_codeobjects.py',
                'amdgpu_function_isa.py': ROOT / 'tools/qualification/amdgpu_function_isa.py',
                'audit-ordered.py': H / 'audit-ordered.py', 'build-ordered.py': H / 'build-ordered.py'})
for name, source in mapping.items():
    assert source.is_file() and not source.is_symlink()
    shutil.copyfile(source, package / name)
old_contract = read(w / 'contract.json')
contract = dict(input_sha256={name: sha(package / name) for name in mapping},
                candidate_symbols=[old_contract['graph_definitions']['LIE_HCU_PRIVATE_NORMAL'],
                                   old_contract['graph_definitions']['LIE_HCU_PRIVATE_WITNESS']],
                native_image_sha256=old_contract['expected_image_sha256']['parent'],
                prior_candidate_image_sha256=old_contract['expected_image_sha256']['candidate'],
                expected_build_info=old_contract['expected_build_info'])
(package / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {file.name: dict(bytes=file.stat().st_size, sha256=sha(file)) for file in package.iterdir() if file.is_file()}
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name in sorted(inventory):
        info = tarfile.TarInfo(name)
        info.size = inventory[name]['bytes']
        info.mode = 0o644
        archive.addfile(info, io.BytesIO((package / name).read_bytes()))
for file in H.glob('*.py'):
    ast.parse(file.read_bytes())
result = dict(passed=True, GPU_used=False, new_remote_work=False, original_inputs=len(inventory),
              total_input_bytes=sum(pin['bytes'] for pin in inventory.values()),
              archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
              native_object_sha256=sha(package / 'native.o'), native_control_recompile_planned=False,
              single_private_HIP_compile_planned=True, host_fixture_recompile_planned=False,
              source_sha256={str(source.relative_to(ROOT)): sha(source) for source in mapping.values()},
              composer_sha256=sha(ROOT / 'tools/qualification/hc-up-subwave-compose.py'), future_grant=False)
(H / 'workspace-export.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, input_files=len(inventory), input_bytes=result['total_input_bytes'], GPU_used=False)))
