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
manifest=read(H/'package/workspace-inputs.json')
fixture=read(P/'validation-fixture.json')
fixture.update(label=LABEL,schema=schema)
fixture['local_inputs']={k:str(H.relative_to(ROOT)/'package'/k)if k in ('workspace.tar.gz','workspace-inputs.json')else str(H.relative_to(ROOT)/k)for k in fixture['local_inputs']}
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
print(json.dumps(dict(passed=True,source_capsule=read(H/'package-verification.json')['archive_sha256'],GPU_used=False,remote_stage=False)))
