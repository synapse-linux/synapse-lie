# SPDX-License-Identifier: MIT
"""Reuse actual failed-R858 outputs; no numerical recompile or GPU work."""
import ast,hashlib,io,json,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
P=H.parent/'r858-q8-weight-cache-hint-build'
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
OLD='lie-q8-weight-cache-hint-build-20261107-r858'
LABEL='lie-q8-weight-cache-hint-finish-20261107-r859'
oldschema='synapse-lie.q8-weight-cache-hint-build.v1'
schema='synapse-lie.q8-weight-cache-hint-finish.v1'
r=P/OLD;w=r/'workspace';n=w/'build/numerical'
strong=read(r/'strong-closure.json');verified=read(P/'verification.json')
assert not verified['passed'] and verified['external_passed'] and verified['full_build_outputs_collected']
for name,digest in strong['artifact_hashes'].items():assert sha((r/name).read_bytes())==digest,name
payload={}
with tarfile.open(P/'package/workspace.tar.gz','r:gz')as t:
 for m in t.getmembers():
  assert m.isfile()
  payload[m.name]=t.extractfile(m).read()
original=read(P/'package/workspace-inputs.json')
assert set(original)==set(payload)
for name,row in original.items():assert sha(payload[name])==row['sha256'] and len(payload[name])==row['bytes']
for name in payload:
 if name.startswith(('tools/','include/','src/','kernels/','tests/')) or name=='LICENSE':
  current=(ROOT/name).read_bytes()
  assert current==payload[name] or name=='tools/qualification/q8_weight_cache_hint/CMakeLists.txt',name
  payload[name]=current
payload['build-q8-weight-hint.py']=(H/'build-q8-weight-hint.py').read_bytes()
imports={}
def add(name,path):
 oldname=str(path.relative_to(r));data=path.read_bytes()
 assert sha(data)==strong['artifact_hashes'][oldname]
 payload[name]=data
 imports[name]=dict(sha256=sha(data),bytes=len(data),original_scope=OLD,original_path=oldname)
for role,target in [('control','q8_weight_control_numeric'),('candidate','q8_weight_hint_numeric')]:
 paths=list((n/'CMakeFiles'/(target+'.dir')).rglob('*.hip.o'));assert len(paths)==1
 add('inputs/'+role+'.o',paths[0])
for name in sorted({f'q8-weight-hint-loads-{h}-{m}'for h in [0,1]for m in ['normal','sanitized']}|{'q8-weight-hint-entry-normal','q8-weight-hint-entry-sanitized'}):
 add('inputs/numerical-tests/'+name,n/name)
add('inputs/original-numerical-compile-commands.json',n/'compile_commands.json')
bitcode=sorted(p for p in n.rglob('*.bc')if '/q8_weight_'in str(p))
assert len(bitcode)==4
for i,p in enumerate(bitcode):add(f'inputs/bitcode/module-{i:03d}.bc',p)
reuse=dict(original_scope_failed=True,compiled_objects_verified=True,
 original_plan_sha256=sha((P/'masked-build-plan.json').read_bytes()),
 original_strong_sha256=sha((r/'strong-closure.json').read_bytes()),
 original_release_sha256=sha((r/'release.json').read_bytes()),
 only_source_change='Ninja audit stamp outside exclusively created audit directory',
 numerical_kernel_and_CPU_test_source_unchanged=True,imports=imports,
 actual_original_numerical_HIP_units=2,new_numerical_compilation=False,GPU_used=False)
payload['reused-numerical-inputs.json']=(json.dumps(reuse,indent=2)+'\n').encode()
(H/'package').mkdir()
archive=H/'package/workspace.tar.gz'
with tarfile.open(archive,'w:gz')as t:
 for name,data in sorted(payload.items()):
  info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o500 if name.startswith('inputs/numerical-tests/')else 0o400
  t.addfile(info,io.BytesIO(data))
manifest={name:dict(bytes=len(data),sha256=sha(data))for name,data in sorted(payload.items())}
(H/'package/workspace-inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
package=dict(passed=True,source_members=len(payload),archive_bytes=archive.stat().st_size,
 archive_sha256=sha(archive.read_bytes()),manifest_sha256=sha((H/'package/workspace-inputs.json').read_bytes()),
 model_payload_included=False,GPU_used=False,new_numerical_compilation=False,
 imported_numerical_objects=2,imported_numerical_test_executables=6,imported_compiler_bitcode_modules=4,
 original_failure_preserved=True,planned_actual_CTests=15,reused_input_provenance=reuse)
(H/'package-verification.json').write_text(json.dumps(package,indent=2)+'\n')
for name in ['build-controller.py','owned-build-helpers.py','helper-preservation.json','build-case.py','launch-build.py','drive-build.py','external-build-check.py','collect-build.py','safe-extraction.py','observe-live.py','test-build-method.py']:
 data=(P/name).read_text().replace(OLD,LABEL).replace(oldschema,schema)
 (H/name).write_text(data)
fixture=read(P/'validation-fixture.json')
fixture.update(label=LABEL,schema=schema)
fixture['local_inputs']={k:str(H.relative_to(ROOT)/'package'/k)if k.startswith('workspace.')else str(H.relative_to(ROOT)/k)for k in fixture['local_inputs']}
for name,path in fixture['local_inputs'].items():
 b=(ROOT/path).read_bytes();fixture['staged_sha256'][name]=sha(b);fixture['staged_sizes'][name]=len(b)
fixture['runner_source_sha256']=fixture['staged_sha256']['build-controller.py']
fixture['local_source_inventory_sha256']=sha(json.dumps(manifest,sort_keys=True).encode())
(H/'validation-fixture.json').write_text(json.dumps(fixture,indent=2)+'\n')
s=(P/'freeze-build.py').read_text()
s=s.replace('Freeze Q8 build only after actual HC R857 retirement and fresh live checks.','Freeze reused-Q8 link/test only after failed R858 retirement and fresh live checks.')
s=s.replace("PARENT = E/'r857-hc-down-panel-pair-component'","PARENT = E/'r858-q8-weight-cache-hint-build'")
a=s.index("    driver=read(PARENT/");b=s.index("    spec = importlib",a)
s=s[:a]+'''    driver=read(PARENT/'actual-masked-build-driver-result.json')
    assert driver['actual_child_exit_code']==1 and not driver['timeout'] and driver['error'] is None
    old=read(PARENT/'masked-build-plan.json');root=PARENT/old['label']
    verified=read(PARENT/'verification.json');external=read(PARENT/'external-check.json')
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    assert not verified['passed'] and verified['external_passed'] and verified['full_build_outputs_collected'] and external['passed']
    assert sha(PARENT/'masked-build-plan.json')==sha(root/'plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert not strong['passed'] and not release['passed'] and release['future_grant']is False
    assert read(PARENT/'external-check-exit.json')['actual_exit_code']==0
    assert external['boot_matches'] and external['receipts_match'] and external['model_metadata_unchanged']
    assert len(external['scans'])==2
    assert all(not scan['owned_pids'] and not scan['kfd'] and not any(scan['groups'].values())for scan in external['scans'])
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==680
    for name,digest in strong['artifact_hashes'].items():assert sha(root/name)==digest,name
    commands=read(root/'workspace/build/commands.json')
    assert [(x['name'],x['actual_exit_code'])for x in commands]==[('numerical-configure',0),('numerical-compile',1)]
    assert read(root/'build-case-result.json')['actual_exit_code']==1
    audit=read(PARENT/'post-review/machine-audit/audit.json')
    assert audit['passed'] and audit['control_extraction_machine_function_metadata_descriptor_exact']
''' + s[b:]
s=s.replace("plan_sha256=sha(PARENT/'window-plan.json')","plan_sha256=sha(PARENT/'masked-build-plan.json'),workload_passed=False,original_failure_preserved=True")
s=s.replace('Two original-Q8 numerical HIP translation units, native-control extraction-neutrality and mandatory complete machine audit; retain compiler IR, link the unchanged shared operator fixture from audited objects, run six numerical and nine component CTests and masked build-info.','Reuse exactly two actual R858 numerical HIP objects and six compiled numerical test executables without numerical recompilation. Configure the corrected stamp recipe, rerun complete machine audit against the selected reference, execute six numerical CTests, retain/disassemble four saved compiler-bitcode modules, compile/link only fixture support and run nine component CTests plus masked build-info.')
(H/'freeze-build.py').write_text(s)
for p in H.glob('*.py'):ast.parse(p.read_text())
print(json.dumps({k:v for k,v in package.items()if k!='reused_input_provenance'}))
