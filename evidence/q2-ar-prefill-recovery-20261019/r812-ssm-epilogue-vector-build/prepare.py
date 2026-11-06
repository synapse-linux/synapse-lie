# SPDX-License-Identifier: MIT
"""Reuse the qualified lifecycle and package current owned SSM sources only."""
import ast,copy,gzip,hashlib,importlib.util,io,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r809-q2-feature64-link';PREP=E/'r811-ssm-epilogue-vector-preparation'
LABEL='lie-ssm-epilogue-vector-build-20261106-r812'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
read=lambda p:json.loads(p.read_bytes())


def main():
    assert not(H/'preparation.json').exists(),'No implicit scope overwrite'
    verification=read(PREP/'verification.json');assert verification['passed']
    for name,digest in verification['source_sha256'].items():assert sha((R/name).read_bytes())==digest,name
    assert read(PREP/'final-checks.json')['passed']
    previous='lie-q2-feature64-link-20261106-r809'
    # Only scope coordinates change. All actual lifecycle functions/helpers
    # and extraction/transport/retirement bodies remain exactly qualified.
    for name in ['build-controller.py','launch-build.py','drive-build.py',
                 'collect-build.py','external-build-check.py','safe-extraction.py','test-build-method.py']:
        text=(OLD/name).read_text()
        if name=='build-controller.py':
            assert text.count(previous)==1
            text=text.replace(previous,LABEL).replace('synapse-lie.q2-feature64-build.v1','synapse-lie.ssm-epilogue-vector-build.v1')
        elif name=='external-build-check.py':
            assert text.count(previous)==1;text=text.replace(previous,LABEL)
        (H/name).write_text(text)
    # The qualified helper source is embedded literally in the tracked keeper.
    # Preserve its trailing bytes; do not normalize it for a whitespace check.
    tree=ast.parse((H/'build-controller.py').read_bytes())
    literals=[n.value.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name)and t.id=='HELPER_SOURCE'for t in n.targets)
        and isinstance(n.value,ast.Constant)and isinstance(n.value.value,str)]
    assert len(literals)==1
    (H/'owned-build-helpers.py').write_text(literals[0])
    # The safe workspace unpacker and bounded build child are also unchanged.
    old_case=E/'r772-ssm-stage32-build-r2/build-case.py'
    (H/'build-case.py').write_bytes(old_case.read_bytes())
    source=(H/'owned-build-helpers.py').read_text()
    old_preservation=read(OLD/'helper-preservation.json')
    bodies={}
    for n in ast.parse(source).body:
        if isinstance(n,ast.FunctionDef):
            body=''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
            bodies[n.name]=sha(body.encode())
    assert bodies==old_preservation['exact_function_bodies']
    (H/'helper-preservation.json').write_text(json.dumps(dict(exact_function_bodies=bodies,
        preserved_from=str(OLD.relative_to(R)),actual_lifecycle_changes=False),indent=2)+'\n')
    payloads={}
    for base in ('include','kernels/hip/qwen_flash'):
        for p in(R/base).rglob('*'):
            if p.is_file()and p.suffix in('.h','.hpp','.inc'):
                assert not p.is_symlink();payloads[str(p.relative_to(R))]=p.read_bytes()
    names=['LICENSE','third_party/gufo-NOTICE','third_party/gufo-LICENSE',
        'kernels/hip/qwen_flash/f16_projection.hip',
        'src/models/qwen_f16_projection.c','src/models/qwen_ssm_component.c',
        'tools/qualification/ssm-epilogue-vector-compose.py','tools/qualification/ssm-epilogue-vector-audit.py',
        'tools/qualification/ssm-epilogue-vector-build.py','tools/qualification/ssm-epilogue-vector-probe.h',
        'tools/qualification/ssm-epilogue-vector-probe.hip','tools/qualification/test-ssm-epilogue-vector-compose.py',
        'tools/qualification/test-ssm-epilogue-vector-audit.py','tools/qualification/ssm_epilogue_vector/CMakeLists.txt',
        'tools/qualification/ssm-cu-mode-compose.py','tools/qualification/ssm-cu-mode-audit.py',
        'tools/qualification/ssm-grid4-fixed-compose.py','tools/qualification/ssm-grid4-fixed-probe.hip',
        'tools/qualification/ssm-grid4-fixed-entry.inc','tools/qualification/test-ssm-grid4-fixed-entry.cpp',
        'tools/qualification/ssm_cu_mode/native-ABI-fixture.json',
        'tools/qualification/amdgpu_function_isa.py','tools/qualification/hip_codeobjects.py']
    for name in names:payloads[name]=(R/name).read_bytes()
    native=read(PREP/'intake.json')
    archive=E/'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/build/model/libgufo_qwen38_flash_next.a'
    assert sha(archive.read_bytes())==native['native_archive_sha256']
    obj=subprocess.check_output(['ar','p',str(archive),native['native_member']])
    assert sha(obj)==native['native_object_sha256']
    payloads['inputs/native.o']=obj;payloads['inputs/native.hsaco']=(PREP/'native-image.hsaco').read_bytes()
    contract={k:native[k]for k in ['native_object_sha256','native_image_sha256']}
    contract.update(schema='lie.ssm-epilogue-vector-build.v1',
        native_symbols={role:row['ISA']['symbol']for role,row in native['full_function_byte_audit'].items()},
        native_function_sha256={role:row['ISA']['code_sha256']for role,row in native['full_function_byte_audit'].items()},
        preparation_verification_sha256=sha((PREP/'verification.json').read_bytes()),future_grant=False)
    payloads['input-contract.json']=(json.dumps(contract,indent=2)+'\n').encode()
    payloads['build-ssm.py']=b'''# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('ssm_build',root/'tools/qualification/ssm-epilogue-vector-build.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.build(root)
'''
    inventory={n:dict(bytes=len(b),sha256=sha(b))for n,b in sorted(payloads.items())}
    payloads['source-inputs.json']=(json.dumps(inventory,indent=2)+'\n').encode()
    inventory={n:dict(bytes=len(b),sha256=sha(b))for n,b in sorted(payloads.items())}
    package=H/'package';package.mkdir(exist_ok=False)
    for name,raw in payloads.items():
        p=package/'inputs'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    (package/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
    with(package/'workspace.tar.gz').open('xb')as out:
        with gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0)as zipped:
            with tarfile.open(fileobj=zipped,mode='w',format=tarfile.PAX_FORMAT)as t:
                for name,raw in sorted(payloads.items()):
                    info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o644;t.addfile(info,io.BytesIO(raw))
    plan=copy.deepcopy(read(OLD/'masked-build-plan.json'))
    plan.update(schema='synapse-lie.ssm-epilogue-vector-build.v1',label=LABEL,
        test_fixture_only_not_admission=True,authorization='CPU-only validation fixture; not admission')
    module=importlib.util.spec_from_file_location('keeper',H/'build-controller.py')
    keeper=importlib.util.module_from_spec(module);module.loader.exec_module(keeper)
    for name in keeper.STAGED:
        p=package/name if name.startswith('workspace')else H/name
        plan['local_inputs'][name]=str(p.relative_to(R));plan['staged_sizes'][name]=p.stat().st_size
        plan['staged_sha256'][name]=sha(p.read_bytes())
    plan['runner_source_sha256']=sha((H/'build-controller.py').read_bytes());keeper.validate(plan)
    (H/'validation-fixture.json').write_text(json.dumps(plan,indent=2)+'\n')
    result=dict(passed=True,files=len(inventory),bytes=sum(r['bytes']for r in inventory.values()),
        archive_sha256=sha((package/'workspace.tar.gz').read_bytes()),manifest_sha256=sha((package/'workspace-inputs.json').read_bytes()),
        exact_lifecycle_helpers=len(bodies),native_control_imported_exact=True,
        actual_HIP_compiled=False,GPU_used=False,future_grant=False)
    (H/'preparation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
