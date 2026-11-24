# SPDX-License-Identifier: MIT
"""Freeze a private shared-model build; local packaging is not admission."""
import ast
import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r837-indexer-word-client-link-complete'
PARENT=E/'r757-q8-cu-normal-build-r6'
LABEL='lie-indexer-word-model-build-20261107-r840'
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()


def main():
    assert not (H/'preparation.json').exists(),'No implicit rebuild/refreeze'
    local=read(E/'r839-indexer-word-model-integration/analysis.json')
    assert local['passed'] and local['CPU_test_executions']==28 and not local['GPU_used']
    for name,pin in local['source_sha256'].items():
        assert sha((R/name).read_bytes())==pin['sha256'],name
    for name in ['build-controller.py','launch-build.py','drive-build.py','collect-build.py',
        'external-build-check.py','safe-extraction.py','test-build-method.py','build-case.py',
        'owned-build-helpers.py','helper-preservation.json']:
        text=(OLD/name).read_text()
        if name in ('build-controller.py','external-build-check.py'):
            assert text.count('lie-indexer-word-client-link-20261107-r837')==1
            text=text.replace('lie-indexer-word-client-link-20261107-r837',LABEL)
        if name=='build-controller.py':
            text=text.replace('synapse-lie.indexer-word-client-link.v1','synapse-lie.indexer-word-model-build.v1')
        (H/name).write_text(text)
    source=PARENT/'package-inputs';selected=PARENT/'lie-q8-cu-normal-build-20261105-r757/workspace'
    inventory=read(PARENT/'workspace-inputs.json');payload={n:(source/n).read_bytes()for n in inventory}
    assert all(sha(raw)==inventory[n]['sha256']for n,raw in payload.items())
    changes=list(local['source_sha256'])+['tools/qualification/indexer-word-model-build.py',
        'tools/qualification/q8-generic-cu-model-build.py','tools/qualification/hip_codeobjects.py',
        'tools/qualification/amdgpu_function_isa.py']
    for n in changes:payload[n]=(R/n).read_bytes()
    # Current CMake contracts may refer to subsequently added source records.
    # Add missing first-party files without replacing retained model/numerical
    # inputs. The actual model executor/header below remain the selected parent.
    tracked=subprocess.check_output(['git','ls-files','-z','--','cmake','tests','include','adapters',
        'kernels','src','tools/qualification'],cwd=R).decode().split('\0')
    for name in tracked:
        if name and name not in payload and (R/name).is_file():payload[name]=(R/name).read_bytes()
    spec=importlib.util.spec_from_file_location('composer',R/'tools/qualification/indexer-word-model-compose.py')
    composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
    original=(selected/'canonical-executor.cpp').read_bytes();generated,proof=composer.compose(R,original)
    payload['inputs/selected-executor.cpp']=original
    model='vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    payload['inputs/selected-executor.hpp']=payload[model.replace('.cpp','.hpp')]
    payload[model]=generated
    payload['inputs/caller-composition.json']=(json.dumps(proof,indent=2)+'\n').encode()
    parent=read(selected/'build-receipt.json');contract=read(source/'contract.json')
    payload['inputs/selected-build-receipt.json']=(selected/'build-receipt.json').read_bytes()
    for role,pin in parent['archives'].items():
        raw=(selected/pin['path']).read_bytes();assert sha(raw)==pin['sha256']
        payload['inputs/'+Path(pin['path']).name]=raw
    word=E/'r830-indexer-word-build/lie-indexer-word-build-20261106-r830/workspace/build/candidate.o'
    payload['inputs/qualified-word.o']=word.read_bytes()
    assert sha(payload['inputs/qualified-word.o'])=='84c5b5d0a3846cbe910390e81837c12c02473bbc869418ebf18c56628d4e5458'
    payload['inputs/expected-word.hsaco']=(E/'r832-indexer-word-static-audit-complete/numerical-images/candidate-images/co00.hsaco').read_bytes()
    payload['inputs/expected-scorer.hsaco']=(R/'build/q2-indexer-query-reuse8-r514/images-selected_four/co00.hsaco').read_bytes()
    numeric=read(E/'r514-indexer-query-reuse8-preparation/commands.json')
    numeric_argv=next(row['argv']for row in numeric if row['label']=='compile-reuse4')
    mappings={parent['normal_executor_compile_command']['cwd']:'',
        contract['parent_workspace']+'/build/q2-indexer-carry-normal-r406/provider-source':'vendor-selected',
        contract['parent_workspace']+'/tools':'tools',
        str(R/'build/q2-indexer-carry-normal-r406/provider-source'):'vendor-selected',
        str(R/'.deps/gufo-state-access-q2-hc-recovery-r372b'):'vendor-selected',str(R):''}
    c=dict(schema='lie.indexer-word-model-build.v1',selected_workspace=parent['normal_executor_compile_command']['cwd'],
        retained_link_inputs=contract['retained_link_inputs'],include_mappings=mappings,
        selected_image_sha256=parent['parent_image_sha256']+[parent['normal_CU_image_sha256']],
        selected_scorer_compile_argv=numeric_argv,source_changes={n:sha(payload[n])for n in changes},
        numerical_GPU_compilations=1,qualified_word_object_recompiled=False,
        model_inference=False,normal_artifact_promoted=False,future_grant=False)
    payload['input-contract.json']=(json.dumps(c,indent=2)+'\n').encode()
    payload['build-ssm.py']=b'''# SPDX-License-Identifier: MIT
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parent
sys.argv=[str(root/'tools/qualification/indexer-word-model-build.py'),str(root)]
runpy.run_path(sys.argv[0],run_name='__main__')
'''
    rows={n:dict(bytes=len(raw),sha256=sha(raw))for n,raw in sorted(payload.items())}
    payload['source-inputs.json']=(json.dumps(rows,indent=2)+'\n').encode()
    rows={n:dict(bytes=len(raw),sha256=sha(raw))for n,raw in sorted(payload.items())}
    package=H/'package';package.mkdir(exist_ok=False)
    for name,raw in payload.items():
        p=package/'inputs'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    (package/'workspace-inputs.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (package/'workspace.tar.gz').open('xb')as out:
        with gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0)as z:
            with tarfile.open(fileobj=z,mode='w',format=tarfile.PAX_FORMAT)as t:
                for name,raw in sorted(payload.items()):
                    info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o644;t.addfile(info,io.BytesIO(raw))
    text=(H/'build-controller.py').read_text();tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,ast.Assign)and any(
        isinstance(t,ast.Name)and t.id=='INSTALLED'for t in n.targets))
    installed=ast.literal_eval(node.value)
    installed+=list(x['path']for x in contract['retained_link_inputs']if x['path']not in installed)
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(installed)+'\n']
    (H/'build-controller.py').write_text(''.join(lines))
    spec=importlib.util.spec_from_file_location('keeper',H/'build-controller.py')
    k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
    plan=copy.deepcopy(read(OLD/'masked-build-plan.json'))
    plan.update(schema='synapse-lie.indexer-word-model-build.v1',label=LABEL,
        test_fixture_only_not_admission=True,authorization='Local packaging/method fixture only;not admission')
    by_path={row['path']:row for row in plan['installed_files']}
    for row in contract['retained_link_inputs']:by_path[row['path']]=row
    plan['installed_files']=[by_path[name]for name in installed]
    for name in k.STAGED:
        p=package/name if name.startswith('workspace')else H/name
        plan['local_inputs'][name]=str(p.relative_to(R));plan['staged_sizes'][name]=p.stat().st_size
        plan['staged_sha256'][name]=sha(p.read_bytes())
    plan['runner_source_sha256']=sha((H/'build-controller.py').read_bytes())
    plan['local_source_inventory_sha256']=sha((package/'workspace-inputs.json').read_bytes())
    k.validate(plan)
    (H/'validation-fixture.json').write_text(json.dumps(plan,indent=2)+'\n')
    result=dict(passed=True,files=len(rows),bytes=sum(row['bytes']for row in rows.values()),
        archive_sha256=sha((package/'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package/'workspace-inputs.json').read_bytes()),
        source_changes=c['source_changes'],numerical_GPU_compilations_planned=1,
        qualified_word_recompilation_planned=False,GPU_used=False,remote_stage=False,future_grant=False)
    (H/'preparation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
