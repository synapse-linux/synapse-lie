# SPDX-License-Identifier: MIT
"""Bind the already CPU-checked SSM package to the qualified masked keeper."""
import hashlib
import json
from pathlib import Path
import shutil

H = Path(__file__).resolve().parent
E = H.parent
ROOT = H.parents[2]
OLD = E / 'r742-q8-cu-mode-build'
PREP = E / 'r747-ssm-cu-mode-preparation'
LABEL = 'lie-ssm-cu-mode-build-20261105-r748'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
export = json.loads((PREP / 'masked-build-export.json').read_bytes())
assert export['passed'] and not export['candidate_HIP_compiled']
assert sha(PREP / 'masked-build-workspace.tar.gz') == export['package_sha256']
assert sha(PREP / 'masked-build-inputs.json') == export['inventory_sha256']
for name in ('owned-build-helpers.py', 'helper-preservation.json',
             'build-controller-base.py', 'test-build-method.py', 'launch-build.py',
             'drive-build.py', 'collect-build.py'):
    shutil.copyfile(OLD / name, H / name)
source = (OLD / 'build-controller.py').read_text().replace(
    'lie-q8-cu-mode-build-20261105-r742', LABEL).replace(
    'synapse-lie.q8-cu-mode-build.v1', 'synapse-lie.ssm-cu-mode-build.v1')
(H / 'build-controller.py').write_text(source)
(H / 'build-case.py').write_text((OLD / 'build-case.py').read_text().replace(
    'build-corrected.py', 'build-ssm.py'))
(H / 'external-build-check.py').write_text((OLD / 'external-build-check.py').read_text().replace(
    'lie-q8-cu-mode-build-20261105-r742', LABEL))
shutil.copyfile(PREP / 'masked-build-workspace.tar.gz', H / 'workspace.tar.gz')
shutil.copyfile(PREP / 'masked-build-inputs.json', H / 'workspace-inputs.json')
(H / 'workspace-export.json').write_text(json.dumps(dict(
    passed=True, GPU_used=False, archive_sha256=export['package_sha256'],
    manifest_sha256=export['inventory_sha256'], original_package_unchanged=True,
    one_candidate_HIP_compile_planned=True, native_numerical_recompile_planned=False,
    original_export=str((PREP / 'masked-build-export.json').relative_to(ROOT)),
    original_export_sha256=sha(PREP / 'masked-build-export.json')), indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, original_package_unchanged=True)))
