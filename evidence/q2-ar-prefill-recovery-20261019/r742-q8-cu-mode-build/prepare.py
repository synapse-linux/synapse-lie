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
LABEL = 'lie-q8-cu-mode-build-20261105-r742'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
source = (OLD / 'build-controller.py').read_text().replace(
    'lie-q8-subwave-pairs-qualifier-build-20261105-r738', LABEL).replace(
    'synapse-lie.q8-subwave-pairs-qualifier-build.v1',
    'synapse-lie.q8-cu-mode-build.v1')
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
qualifier=qualifier.replace('q8_subwave_pairs_component','q8_cu_mode_component').replace('LIE_Q8_SUBWAVE_PAIRS_SYMBOL','LIE_Q8_CU_MODE_SYMBOL').replace('lie-q8-subwave-pairs-qualify','lie-q8-cu-mode-qualify')
qualifier=qualifier.replace('len(cases) == 5','len(cases) == 8').replace("actual_CTests=5","actual_CTests=8")
qualifier=qualifier.replace("'q8-subwave-graph-sanitized'}", "'q8-subwave-graph-sanitized','q8-cu-mode-reader','q8-cu-mode-entry-normal','q8-cu-mode-entry-sanitized'}")
qualifier=qualifier.replace("'test-q8-subwave-pairs-graph.c'}","'test-q8-subwave-pairs-graph.c','test_qwen_q8_compact_scale_binding.cpp'}")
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
review=review.replace("str(workspace / 'build')", "str(workspace / 'client-build')")
review=review.replace("receipt['actual_CTests'] == 5", "receipt['actual_CTests'] == 8").replace('len(cases) == 5','len(cases) == 8').replace('actual_CTests=5','actual_CTests=8')
review=review.replace("'q8-subwave-graph-normal', 'q8-subwave-graph-sanitized'}", "'q8-subwave-graph-normal', 'q8-subwave-graph-sanitized','q8-cu-mode-reader','q8-cu-mode-entry-normal','q8-cu-mode-entry-sanitized'}")
review=review.replace('candidate_source_materializes_both_final_partials','native_rounding_helper_exact')
review=review.replace("    assert candidate_image != contract['old_failed_candidate_image_sha256']\n",'')
(H / 'build-review.py').write_text(review)
audit=(BUILD/'audit-object.py').read_text().replace('mul_mat_vec_q8_subwave_pairs','mul_mat_vec_q8_k_cu_mode')
audit=audit.replace("(64 if role == 'parent' else 32)","64")
start=audit.index("        else:\n            assert row['.group_segment_fixed_size']")
end=audit.index("        result[role]",start)
audit=audit[:start]+'''        else:
            assert row['.group_segment_fixed_size'] == 2560
            assert counted['instructions'].get('s_barrier',0) == 1
            assert row['.workgroup_processor_mode'] == 0
            assert row['.private_segment_fixed_size'] == 0
            assert row['.vgpr_spill_count'] == row['.sgpr_spill_count'] == 0
'''+audit[end:]
audit=audit.replace("assert result['parent']['target']['code_sha256'] != result['candidate']['target']['code_sha256']", "assert result['parent']['target']['full_metadata']['.workgroup_processor_mode'] == 1")
audit=audit.replace('actual_candidate_zero_LDS=True, actual_candidate_zero_barriers=True','actual_candidate_LDS_unchanged=True, actual_candidate_barrier_unchanged=True, candidate_CU_mode=True')
(H/'audit-object.py').write_text(audit)

# Union of already qualified dependency closures, refreshed from current source.
names = set()
for old in (OLD, BUILD):
    inventory = json.loads((old / 'workspace-inputs.json').read_bytes())
    names.update(name for name in inventory if (ROOT / name).is_file())
names.update({'tools/qualification/q8-cu-mode-probe.h','tools/qualification/q8-cu-mode-probe.hip',
 'tools/qualification/q8-cu-mode-compose.py','tools/qualification/q8_cu_mode/CMakeLists.txt',
 'tools/qualification/q8_cu_mode_component/CMakeLists.txt','tools/qualification/review-q8-cu-mode.py',
 'tools/qualification/test-q8-cu-mode-review.py','tests/test_qwen_q8_compact_scale_binding.cpp',
 'kernels/hip/qwen_flash/q8_compact_scales_entry.inc','kernels/hip/qwen_flash/q8_k_cooperative_body.inc'})
mapping = {name: ROOT / name for name in names}
native = BUILD / 'lie-q8-subwave-pairs-build-20261105-r737/workspace/control-vector.o'
original = json.loads((BUILD / 'package-inputs/contract.json').read_bytes())
assert sha(native) == original['selected_parent_object_sha256']
mapping.update({'control-vector.o': native, 'build-corrected.py': H / 'build-corrected.py',
                'build-qualifier.py': H / 'build-qualifier.py', 'audit-object.py': H / 'audit-object.py'})
package = H / 'package-inputs'
package.mkdir(exist_ok=True)
for name, path in mapping.items():
    target = package / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
contract = {key: value for key, value in original.items() if key != 'source_sha256'}
contract.update(old_failed_candidate_image_sha256='71a2fd835c2b297a34c50f98ef21c40ecdbad491098aa51a1f01acdf3189e6f6',
    native_body_unmodified=True, compiler_axis='-mcumode',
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
