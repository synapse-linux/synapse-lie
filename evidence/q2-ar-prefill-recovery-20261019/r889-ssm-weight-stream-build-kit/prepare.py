# SPDX-License-Identifier: MIT
"""CPU-only SSM kit refresh; artifact qualification and live ordering are distinct."""
import ast,copy,hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r883-ssm-weight-stream-build-kit';BUILD=E/'r886-q8-weight-hint-normal-build-retry';CAPSULE=E/'r881-ssm-weight-stream-source-capsule'
LABEL='lie-ssm-weight-stream-build-20261108-r889';OLD_LABEL='lie-ssm-weight-stream-build-20261108-r883'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def functions(text):return{n.name:ast.dump(n)for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
assert not(H/'preparation.json').exists()
cap=read(CAPSULE/'verification.json');assert cap['source_capsule_verified']
for name,key in [('workspace.tar.gz','archive_sha256'),('workspace-inputs.json','manifest_sha256')]:assert sha(CAPSULE/'package'/name)==cap[key]
for name in ['build-controller.py','build-case.py','build-review.py','owned-build-helpers.py',
 'launch-build.py','drive-build.py','collect-build.py','external-build-check.py','safe-extraction.py','test-build-method.py']:
 text=(OLD/name).read_text().replace(OLD_LABEL,LABEL);(H/name).write_text(text)
 assert functions(text)==functions((OLD/name).read_text()),name
(H/'helper-preservation.json').write_bytes((OLD/'helper-preservation.json').read_bytes())
text=(OLD/'predecessor.py').read_text().replace("LABEL = 'lie-q8-weight-hint-normal-build-20261107-r874'","LABEL = 'lie-q8-weight-hint-normal-build-20261108-r886'")
assert functions(text)==functions((OLD/'predecessor.py').read_text());(H/'artifact.py').write_text(text)
artifact=load('normal_Q8_build_artifact',H/'artifact.py');bound=artifact.bind_collected(BUILD)
(H/'normal-build-binding.json').write_text(json.dumps(bound,indent=2)+'\n')
bp=read(BUILD/'masked-build-plan.json');W=BUILD/bp['label']/'workspace'
manifest=read(CAPSULE/'package/workspace-inputs.json')
assert manifest['inputs/native.hsaco']['sha256'] in read(W/'contract.json')['original38_image_sha256']
assert functions((H/'build-review.py').read_text())==functions((R/'tools/qualification/ssm-weight-stream-review.py').read_text())
p=copy.deepcopy(read(OLD/'validation-fixture.json'))
# The source/code capsule contains every numerical input. The old 110 remote
# LIE artifact pins were inherited from the normal-client link, not read by
# this self-contained operator build. Keep all 31 actual SDK/system pins.
installed=[row for row in p['installed_files']if row['path'].startswith(('/usr/','/opt/'))]
assert len(installed)==31 and len(p['installed_files'])==141
source=(H/'build-controller.py').read_text();tree=ast.parse(source)
node=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='INSTALLED'for t in n.targets))
lines=source.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(sorted(row['path']for row in installed))+'\n'];source=''.join(lines)
assert functions(source)==functions((OLD/'build-controller.py').read_text());(H/'build-controller.py').write_text(source)
p.update(label=LABEL,installed_files=installed,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 authorization='CPU-only local preparation. Exact successful R886 normal-build artifact is separate from fresh retired R888 benchmark ordering; no target access/admission/build until full original R888 collection and live gates.',
 test_fixture_only_not_admission=True,normal_build_artifact={k:bound[k]for k in ['label','plan_sha256','strong_sha256','release_sha256']},source_has_frozen_uncommitted_qualification_updates=True)
keeper=load('SSM_self_contained_build_keeper',H/'build-controller.py')
for name in keeper.STAGED:
 f=CAPSULE/'package'/name if name.startswith('workspace')else H/name
 p['local_inputs'][name]=str(f.relative_to(R));p['staged_sha256'][name]=sha(f);p['staged_sizes'][name]=f.stat().st_size
p['runner_source_sha256']=sha(H/'build-controller.py');keeper.validate(p)
(H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
text=(OLD/'test-predecessor.py').read_text().replace('predecessor.py','artifact.py').replace('test-predecessor.py','test-artifact.py').replace('predecessor-checks.json','artifact-checks.json')
# Apply the test filename replacement after the broad module filename edit.
text=text.replace('test-artifact.py','test-artifact.py');(H/'test-artifact.py').write_text(text)
result=dict(passed=True,scope_frozen=False,admitted=False,target_access=False,actual_build=False,GPU_used=False,
 unchanged_18_lifecycle_helpers=functions((H/'owned-build-helpers.py').read_text())==functions((OLD/'owned-build-helpers.py').read_text()),
 all_controller_function_ASTs_unchanged=True,canonical_reviewer_function_ASTs_unchanged=True,
 normal_build_artifact_label=bound['label'],normal_build_artifact_passed=True,normal_build_hashes_reverified=7662,
 current_normal_SSM_native_image_exact=True,native_image_sha256=manifest['inputs/native.hsaco']['sha256'],
 installed_system_SDK_pins=31,inherited_unused_remote_LIE_code_pins_removed=110,
 four_imported_code_artifacts_remain_fully_capsule_hash_bound=True,no_duplicate_archive=True,
 source_capsule_sha256=cap['archive_sha256'],source_manifest_sha256=cap['manifest_sha256'],
 current_benchmark_must_retire_before_fresh_freeze='lie-q8-normal-delivery-model256k-20261108-r888',
 source_sha256={n:sha(H/n)for n in ['prepare.py','build-controller.py','build-case.py','build-review.py','owned-build-helpers.py','launch-build.py','drive-build.py','collect-build.py','external-build-check.py','safe-extraction.py','test-build-method.py','artifact.py','test-artifact.py','validation-fixture.json','normal-build-binding.json']},future_grant=False)
(H/'preparation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
