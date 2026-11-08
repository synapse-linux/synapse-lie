# SPDX-License-Identifier: MIT
"""Repackage the exact failed R874 capsule with only the R885 test correction."""
import hashlib,io,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r874-q8-weight-hint-normal-build'
LABEL='lie-q8-weight-hint-normal-build-20261108-r886'
OLD_LABEL='lie-q8-weight-hint-normal-build-20261107-r874'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not(H/'workspace-export.json').exists()
q=read(H.parent/'r885-normal-q8-reference-diagnosis/source-qualification.json');assert q['passed']
for n,pin in q['source_sha256'].items():assert sha(R/n)==pin,n
export=read(OLD/'workspace-export.json')
archive=OLD/'package/workspace.tar.gz';manifest=read(OLD/'package/workspace-inputs.json')
assert sha(archive)==export['package_sha256']
assert sha(OLD/'package/workspace-inputs.json')==export['manifest_sha256']
data={}
with tarfile.open(archive,'r:gz')as source:
 for member in source:
  assert member.isfile()and member.name in manifest and member.name not in data
  bits=source.extractfile(member).read();pin=manifest[member.name]
  assert len(bits)==pin['bytes']and hashlib.sha256(bits).hexdigest()==pin['sha256']
  data[member.name]=bits
assert set(data)==set(manifest)
changes=['tests/qwen_attention_tagged_model_recipe.cmake','tests/qwen_mtp_view_reference.cmake','tests/qwen_mtp_view_reference_edits.json']
for name in changes:data[name]=(R/name).read_bytes()
contract=json.loads(data['contract.json']);commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
contract['source_commit']=commit
for n in changes:
 pin=hashlib.sha256(data[n]).hexdigest();contract['source_sha256'][n]=pin;contract['source_inventory_sha256'][n]=pin
contract['test_only_reference_repair']=dict(record='R885',source_commit=commit,
 original_failed_build_plan_sha256=sha(OLD/'masked-build-plan.json'),
 preserved_historical_R654_sha256='61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7',
 runtime_and_numerical_source_changed=False)
data['contract.json']=(json.dumps(contract,indent=2)+'\n').encode()
changed={n for n,bits in data.items()if n not in manifest or hashlib.sha256(bits).hexdigest()!=manifest[n]['sha256']}
assert changed==set(changes)|{'contract.json'}
assert not(set(manifest)-set(data))
assert contract['expected_executor_sha256']=='e9339144a816740dcd1ba14b028dd8c4d1842b6f60ec4f04bd9c7bf625c263c6'
(H/'contract.json').write_bytes(data['contract.json'])
(H/'provider-identity.cmake').write_bytes(data['provider-identity.cmake'])
for n in ['build-normal.py','build-review.py','build-case.py','build-controller.py','owned-build-helpers.py',
 'helper-preservation.json','drive-build.py','launch-build.py','external-build-check.py','collect-build.py',
 'safe-extraction.py','test-build-method.py','test-normal-method.py','observe-live.py']:
 text=(OLD/n).read_text().replace(OLD_LABEL,LABEL)
 (H/n).write_text(text)
assert (H/'build-normal.py').read_bytes()==data['build-normal.py']
assert (H/'owned-build-helpers.py').read_bytes()==(OLD/'owned-build-helpers.py').read_bytes()
package=H/'package';package.mkdir()
inventory={n:dict(bytes=len(bits),sha256=hashlib.sha256(bits).hexdigest())for n,bits in sorted(data.items())}
with tarfile.open(package/'workspace.tar.gz','w:gz')as dest:
 for name,bits in sorted(data.items()):
  entry=tarfile.TarInfo(name);entry.size=len(bits);entry.mode=0o400;dest.addfile(entry,io.BytesIO(bits))
(package/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
p=read(OLD/'validation-fixture.json');p.update(label=LABEL,source_commit=commit,
 authorization='Standing user authorization for .157 optimization work, CPU100C and owner-waived FDs/ports. Fresh bounded masked retry after failed-but-retired R874; only the exact R885 historical test correction. No model/GPU inference or artifact promotion.',
 test_fixture_only_not_admission=True)
for n in p['local_inputs']:
 f=H/('package/'+n if n.startswith('workspace')else n)
 p['local_inputs'][n]=str(f.relative_to(R));p['staged_sha256'][n]=sha(f);p['staged_sizes'][n]=f.stat().st_size
p['runner_source_sha256']=sha(H/'build-controller.py')
p['local_source_inventory_sha256']=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
(H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
out=dict(passed=True,files=len(data),input_bytes=sum(len(x)for x in data.values()),changed_input_names=sorted(changed),
 parent_package_sha256=export['package_sha256'],parent_plan_sha256=sha(OLD/'masked-build-plan.json'),
 package_sha256=sha(package/'workspace.tar.gz'),manifest_sha256=sha(package/'workspace-inputs.json'),
 runtime_and_numerical_sources_exact_to_failed_R874=True,all_other_input_bytes_exact=True,
 exact_18_lifecycle_helpers=True,source_commit=commit,remote_access=False,actual_build=False,
 GPU_used=False,future_grant=False)
(H/'workspace-export.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
