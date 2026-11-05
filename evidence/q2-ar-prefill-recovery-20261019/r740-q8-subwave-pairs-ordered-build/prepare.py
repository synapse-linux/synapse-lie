# SPDX-License-Identifier: MIT
"""Prepare one corrected candidate compile and its actual GPU qualifier link."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r738-q8-subwave-pairs-qualifier'
BUILD = E / 'r737-q8-subwave-pairs-build'
LABEL = 'lie-q8-subwave-pairs-ordered-build-20261105-r740'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
source = (OLD / 'build-controller.py').read_text().replace(
    'lie-q8-subwave-pairs-qualifier-build-20261105-r738', LABEL).replace(
    'synapse-lie.q8-subwave-pairs-qualifier-build.v1',
    'synapse-lie.q8-subwave-pairs-ordered-build.v1')
(H / 'build-controller.py').write_text(source)
for name in ('owned-build-helpers.py', 'helper-preservation.json', 'build-controller-base.py',
             'test-build-method.py', 'launch-build.py', 'drive-build.py', 'collect-build.py'):
    shutil.copyfile(OLD / name, H / name)
(H / 'build-case.py').write_text((OLD / 'build-case.py').read_text().replace(
    'build-qualifier.py', 'build-corrected.py'))
(H / 'external-build-check.py').write_text((OLD / 'external-build-check.py').read_text().replace(
    'lie-q8-subwave-pairs-qualifier-build-20261105-r738', LABEL))
qualifier = (OLD / 'build-qualifier.py').read_text().replace(
    'workspace / \'build\'', 'workspace / \'client-build\'').replace(
    "path='build/lie-q8-subwave-pairs-qualify'", "path='client-build/lie-q8-subwave-pairs-qualify'").replace(
    "workspace / 'build-receipt.json'", "workspace / 'qualifier-receipt.json'")
(H / 'build-qualifier.py').write_text(qualifier)
review = (OLD / 'build-review.py').read_text().replace(
    "receipt['numerical_translation_units_compiled'] == 0 and not receipt['candidate_recompiled']",
    "receipt['numerical_translation_units_compiled'] == 1 and receipt['candidate_recompiled']")
review = review.replace('numerical_objects_recompiled=False', 'numerical_objects_recompiled=True')
review = review.replace("    return dict(passed=True, plan_sha256", """    import importlib.util
    spec = importlib.util.spec_from_file_location('independent_candidate_audit', workspace / 'audit-object.py')
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    audit = auditor.audit(workspace, root / 'independent-numerical-images')
    assert audit == receipt['corrected_static_audit']
    candidate_image = audit['objects']['candidate']['image_sha256']
    assert candidate_image != contract['old_failed_candidate_image_sha256']
    assert receipt['candidate_source_materializes_both_final_partials']
    return dict(passed=True, plan_sha256""")
# The independent audit also binds actual object metadata and instructions.
(H / 'build-review.py').write_text(review)
shutil.copyfile(BUILD / 'audit-object.py', H / 'audit-object.py')

# Union of already qualified dependency closures, refreshed from current source.
names = set()
for old in (OLD, BUILD):
    inventory = json.loads((old / 'workspace-inputs.json').read_bytes())
    names.update(name for name in inventory if (ROOT / name).is_file())
mapping = {name: ROOT / name for name in names}
native = BUILD / 'lie-q8-subwave-pairs-build-20261105-r737/workspace/control-vector.o'
original = json.loads((BUILD / 'package-inputs/contract.json').read_bytes())
assert sha(native) == original['selected_parent_object_sha256']
mapping.update({'control-vector.o': native, 'build-corrected.py': H / 'build-corrected.py',
                'build-qualifier.py': H / 'build-qualifier.py', 'audit-object.py': H / 'audit-object.py'})
package = H / 'package-inputs'
package.mkdir(exist_ok=False)
for name, path in mapping.items():
    target = package / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
contract = {key: value for key, value in original.items() if key != 'source_sha256'}
contract.update(old_failed_candidate_image_sha256='71a2fd835c2b297a34c50f98ef21c40ecdbad491098aa51a1f01acdf3189e6f6',
    corrected_partial_rounding=True,
    source_sha256={str(path.relative_to(ROOT)): sha(path) for path in mapping.values()})
(package / 'input-contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {str(p.relative_to(package)): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in package.rglob('*') if p.is_file()}
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as output:
    for name, row in sorted(inventory.items()):
        info = tarfile.TarInfo(name)
        info.size, info.mode = row['bytes'], 0o644
        output.addfile(info, io.BytesIO((package / name).read_bytes()))
(H / 'workspace-export.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    qualifier_link_planned=True, numerical_recompile_planned=True, native_control_recompile_planned=False,
    archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
    source_sha256=contract['source_sha256'], input_files=len(inventory)), indent=2) + '\n')
print(json.dumps(dict(passed=True, input_files=len(inventory), GPU_used=False)))
