# SPDX-License-Identifier: MIT
"""Reuse the R812 keeper and exact numerical objects for one masked host link."""
import ast,copy,gzip,hashlib,importlib.util,io,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;OLD=E/'r812-ssm-epilogue-vector-build'
LABEL='lie-ssm-epilogue-vector-link-20261106-r813';read=lambda p:json.loads(p.read_bytes())
sha=lambda raw:hashlib.sha256(raw).hexdigest()


def main():
    assert not(H/'preparation.json').exists()
    before=read(OLD/'masked-build-plan.json');v=read(OLD/'verification.json');assert v['passed']and v['external_passed']
    w=OLD/before['label']/'workspace';proof=read(w/'build/build-receipt.json');assert proof['actual_CTests']==4
    for name in ['build-controller.py','launch-build.py','drive-build.py','collect-build.py',
                 'external-build-check.py','safe-extraction.py','test-build-method.py','build-case.py','helper-preservation.json']:
        raw=(OLD/name).read_bytes()
        if name in ('build-controller.py','external-build-check.py'):
            text=raw.decode();assert text.count(before['label'])==1;text=text.replace(before['label'],LABEL)
            if name=='build-controller.py':text=text.replace('synapse-lie.ssm-epilogue-vector-build.v1','synapse-lie.ssm-epilogue-vector-link.v1')
            raw=text.encode()
        (H/name).write_bytes(raw)
    tree=ast.parse((H/'build-controller.py').read_bytes())
    helpers=next(n.value.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name)and t.id=='HELPER_SOURCE'for t in n.targets))
    assert helpers.encode()==(OLD/'owned-build-helpers.py').read_bytes();(H/'owned-build-helpers.py').write_text(helpers)
    freeze=(OLD/'freeze-build.py').read_text().replace("P=E/'r810-q2-feature64-operator'","P=E/'r812-ssm-epilogue-vector-build'")
    freeze=freeze.replace("P/'window-plan.json'","P/'masked-build-plan.json'").replace("==37","==734")
    freeze=freeze.replace('One isolated SSM epilogue scheduling build: two private HIP objects (unlinked extraction sentinel and candidate), four real CPU CTests and independent full native/private code, ABI and numerical-control audit.',
        'One isolated complete SSM qualifier host link: reuse both qualified private HIP objects/four CTests, compile two host-only client translation units, one new checker CTest, independent complete linked-image and input review. Zero numerical recompilation.')
    (H/'freeze-build.py').write_text(freeze)
    payloads={}
    for name,pin in read(OLD/'package/workspace-inputs.json').items():
        if name.startswith(('include/','kernels/','src/','tools/','third_party/'))or name=='LICENSE':
            p=R/name;assert sha(p.read_bytes())==pin['sha256'];payloads[name]=p.read_bytes()
    Q=R/'tools/qualification'
    for p in Q.iterdir():
        if p.is_file()and(p.suffix in('.h','.hpp')or(p.suffix=='.py'and p.name.startswith(('ssm-','review-ssm-','test-ssm-')))):
            payloads[str(p.relative_to(R))]=p.read_bytes()
    for n in ['tools/qualification/ssm-epilogue-vector-link.py','tools/qualification/ssm-wave16-gpu.cpp',
              'tools/qualification/capture-loaded-main.cpp','tools/qualification/ssm_epilogue_vector_component/CMakeLists.txt',
              'tools/qualification/ssm_stage32_component/symbols.h.in']:
        payloads[n]=(R/n).read_bytes()
    selected=E/'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'
    selected_proof=read(selected/'build-receipt.json')
    for role,entry in [('native-control.a','model'),('native-matrix.a','matrix')]:
        row=selected_proof['archives'][entry];raw=(selected/row['path']).read_bytes()
        assert sha(raw)==row['sha256'];payloads['inputs/'+role]=raw
    audit=proof['static_audit'];payloads['inputs/candidate.o']=(w/'build/candidate.o').read_bytes()
    for role,key in [('parent','native'),('candidate','candidate')]:
        raw=(w/('build/numerical-images/'+key+'-images/co00.hsaco')).read_bytes()
        assert sha(raw)==audit['roles'][key]['image_sha256'];payloads['inputs/expected-'+role+'.hsaco']=raw
    payloads['inputs/qualified-static-audit.json']=(w/'build/numerical-images/ISA-audit.json').read_bytes()
    contract=dict(schema='lie.ssm-epilogue-vector-link.v1',native_object_sha256=audit['roles']['native']['object_sha256'],
        objects={n:sha(b)for n,b in payloads.items()if n.startswith('inputs/')},
        symbols={name:audit['roles'][role]['kernels'][part]['full_metadata']['.name']for name,role,part in
                 [('native','native','projection'),('candidate','candidate','projection'),('boundary','native','boundary'),('candidate_boundary','candidate','boundary')]},
        function_sha256={role:audit['roles'][key]['kernels']['projection']['ISA']['code_sha256']for role,key in [('parent','native'),('candidate','candidate')]},
        sentinel_image_sha256=audit['roles']['sentinel']['image_sha256'],
        retained_build_plan_sha256=sha((OLD/'masked-build-plan.json').read_bytes()),retained_actual_CTests=4)
    payloads['input-contract.json']=(json.dumps(contract,indent=2)+'\n').encode()
    payloads['build-ssm.py']=b'''# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('ssm_link',root/'tools/qualification/ssm-epilogue-vector-link.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.link(root)
'''
    rows={n:dict(bytes=len(b),sha256=sha(b))for n,b in sorted(payloads.items())}
    payloads['source-inputs.json']=(json.dumps(rows,indent=2)+'\n').encode()
    rows={n:dict(bytes=len(b),sha256=sha(b))for n,b in sorted(payloads.items())}
    package=H/'package';package.mkdir()
    for n,b in payloads.items():
        p=package/'inputs'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    (package/'workspace-inputs.json').write_text(json.dumps(rows,indent=2)+'\n')
    with(package/'workspace.tar.gz').open('xb')as out:
        with gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0)as z:
            with tarfile.open(fileobj=z,mode='w',format=tarfile.PAX_FORMAT)as t:
                for n,b in sorted(payloads.items()):
                    info=tarfile.TarInfo(n);info.size=len(b);info.mode=0o644;t.addfile(info,io.BytesIO(b))
    p=copy.deepcopy(before);p.update(schema='synapse-lie.ssm-epilogue-vector-link.v1',label=LABEL,
        test_fixture_only_not_admission=True,authorization='CPU-only method fixture; not admission')
    s=importlib.util.spec_from_file_location('keeper',H/'build-controller.py');k=importlib.util.module_from_spec(s);s.loader.exec_module(k)
    for n in k.STAGED:
        f=package/n if n.startswith('workspace')else H/n
        p['local_inputs'][n]=str(f.relative_to(R));p['staged_sha256'][n]=sha(f.read_bytes());p['staged_sizes'][n]=f.stat().st_size
    p['runner_source_sha256']=sha((H/'build-controller.py').read_bytes());k.validate(p)
    (H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
    report=dict(passed=True,archive_sha256=sha((package/'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package/'workspace-inputs.json').read_bytes()),files=len(rows),
        source_numerical_objects_reused=True,actual_HIP_compiled=False,GPU_used=False,future_grant=False)
    (H/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
