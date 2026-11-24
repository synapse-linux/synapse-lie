# SPDX-License-Identifier: MIT
"""Freeze selected-parent source/object inputs for a paired host-only Q8 build."""
import ast,copy,gzip,hashlib,importlib.util,io,json,shlex,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r813-ssm-epilogue-vector-link';SELECTED=E/'r757-q8-cu-normal-build-r6'
LABEL='lie-q8-compatible-model-build-20261106-r821'
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()


def main():
    assert not(H/'preparation.json').exists()
    before=read(OLD/'masked-build-plan.json')
    for name in ['build-controller.py','launch-build.py','drive-build.py','collect-build.py',
                 'external-build-check.py','safe-extraction.py','test-build-method.py','build-case.py','helper-preservation.json']:
        raw=(OLD/name).read_bytes()
        if name in ('build-controller.py','external-build-check.py'):
            text=raw.decode();assert text.count(before['label'])==1
            text=text.replace(before['label'],LABEL)
            if name=='build-controller.py':text=text.replace('synapse-lie.ssm-epilogue-vector-link.v1','synapse-lie.q8-compatible-model-build.v1')
            raw=text.encode()
        if name=='build-case.py':raw=raw.replace(b'workspace/build-ssm.py',b'workspace/build-model.py')
        if name=='collect-build.py':raw=(H/'collect-build.py').read_bytes()
        (H/name).write_bytes(raw)
    controller=(H/'build-controller.py').read_text();tree=ast.parse(controller)
    helpers=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and
        any(isinstance(t,ast.Name) and t.id=='HELPER_SOURCE' for t in n.targets))
    (H/'owned-build-helpers.py').write_text(helpers)
    assert helpers.encode()==(OLD/'owned-build-helpers.py').read_bytes()
    parent_root=SELECTED/'package-inputs';selected=SELECTED/'lie-q8-cu-normal-build-20261105-r757/workspace'
    parent=read(selected/'build-receipt.json');contract=read(parent_root/'contract.json')
    original_inventory=read(SELECTED/'workspace-inputs.json')
    payload={n:p.read_bytes() for n in original_inventory
        if (p:=parent_root/n).is_file()}
    assert set(payload)==set(original_inventory)
    assert all(sha(b)==original_inventory[n]['sha256'] for n,b in payload.items())
    # All touched parent contracts are exactly the selected build before R815.
    same=['include/lie/qwen_matrix.h','include/lie/gpu_graphs.h','src/gpu_graphs.c',
        'src/models/qwen_kernel_plan.c','adapters/gufo_matrix_plan.hpp',
        'include/lie/qwen_vector.h','adapters/gufo.cpp']
    for n in same:
        assert subprocess.check_output(['git','show','a0c3a738f^:'+n],cwd=R)==payload[n],n
    source_changes=['include/lie/qwen_matrix.h','include/lie/gpu_graphs.h',
        'include/lie/qwen_q8_generic_cu.h','src/gpu_graphs.c',
        'src/models/qwen_kernel_plan.c','src/models/qwen_q8_generic_cu.c',
        'src/models/qwen_q8_generic_cu_submit.c','adapters/gufo_matrix_plan.hpp',
        'kernels/hip/qwen_flash/q8_generic_cu_residency.hip',
        'tests/test_qwen_q8_generic_cu_context.c',
        'tools/qualification/q8-generic-cu-model-compose.py',
        'tools/qualification/test-q8-generic-cu-model-compose.py',
        'tools/qualification/test-q8-generic-cu-model-key.cpp',
        'tools/qualification/q8_generic_cu_model/CMakeLists.txt',
        'tools/qualification/q8-generic-cu-model-build.py',
        'tools/qualification/check-q8-generic-cu-semantic-seams.py',
        'tools/qualification/check-q8-generic-cu-ABI.py']
    for n in source_changes:payload[n]=(R/n).read_bytes()
    for n in ['tools/qualification/hip_codeobjects.py','tools/qualification/amdgpu_function_isa.py']:
        payload[n]=(R/n).read_bytes()
    spec=importlib.util.spec_from_file_location('compose',R/'tools/qualification/q8-generic-cu-model-compose.py')
    compose=importlib.util.module_from_spec(spec);spec.loader.exec_module(compose)
    original=(selected/'canonical-executor.cpp').read_bytes();generated,proof=compose.compose(original)
    payload['inputs/selected-executor.cpp']=original
    payload[str((SELECTED/'lie-q8-cu-normal-build-20261105-r757/workspace/canonical-executor.cpp').relative_to(R))]=original
    payload['vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp']=generated
    payload['inputs/caller-composition.json']=(json.dumps(proof,indent=2)+'\n').encode()
    header_name='vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp'
    original_header=payload[header_name]
    generated_header,header_proof=compose.compose_header(original_header)
    assert sha(original_header)==original_inventory[header_name]['sha256']
    payload['inputs/selected-executor.hpp']=original_header
    payload[header_name]=generated_header
    historical_header=SELECTED/'lie-q8-cu-normal-build-20261105-r757/workspace'/header_name
    payload[str(historical_header.relative_to(R))]=original_header
    payload['inputs/header-composition.json']=(json.dumps(header_proof,indent=2)+'\n').encode()
    payload['inputs/selected-build-receipt.json']=(selected/'build-receipt.json').read_bytes()
    selected_workspace=parent['normal_executor_compile_command']['cwd']
    for role,pin in parent['archives'].items():
        raw=(selected/pin['path']).read_bytes();assert sha(raw)==pin['sha256']
        payload['inputs/'+Path(pin['path']).name]=raw
    adapter=next(row for row in contract['retained_link_inputs'] if row['path'].endswith('/liblie_gufo.a'))
    path=R/adapter['path'].removeprefix(contract['parent_workspace']+'/')
    assert sha(path.read_bytes())==adapter['sha256'];payload['inputs/liblie_gufo.a']=path.read_bytes()
    numeric_root=E/'r805-q8-generic-cu-build-retry/lie-q8-generic-cu-build-20261106-r805/workspace'
    numeric=read(numeric_root/'build/build-receipt.json');cu=numeric['roles']['CU_candidate']
    numeric_prefix=cu['object_path'].split('/build/private/')[0]
    numeric_object=numeric_root/cu['object_path'].removeprefix(numeric_prefix+'/')
    assert sha(numeric_object.read_bytes())==cu['object_sha256']
    payload['inputs/qualified-generic-cu.o']=numeric_object.read_bytes()
    payload['inputs/qualified-static-receipt.json']=(numeric_root/'build/build-receipt.json').read_bytes()
    # Capture the original adapter's actual Ninja rule, not an invented profile.
    ninja=(R/'build/q2-product-recovery-r372/build.ninja').read_text()
    anchor='build CMakeFiles/lie_gufo.dir/adapters/gufo.cpp.o: '
    assert ninja.count(anchor)==1
    block=ninja[ninja.index(anchor):].split('\n\n',1)[0]
    properties={line.strip().split(' = ',1)[0]:line.strip().split(' = ',1)[1]
        for line in block.splitlines()[1:] if ' = ' in line}
    argv=['/usr/bin/c++',*shlex.split(properties['DEFINES']),*shlex.split(properties['INCLUDES']),
        *shlex.split(properties['FLAGS']),'-o','PLACEHOLDER','-c',str(R/'adapters/gufo.cpp')]
    payload['inputs/adapter-original-ninja-rule.txt']=block.encode()+b'\n'
    mappings={selected_workspace:'',contract['parent_workspace']+'/build/q2-indexer-carry-normal-r406/provider-source':'vendor-selected',
        contract['parent_workspace']+'/tools':'tools',
        str(R/'.deps/gufo-state-access-q2-hc-recovery-r372b'):'vendor-selected',str(R):''}
    c=dict(schema='lie.q8-generic-cu-model-build.v1',selected_workspace=selected_workspace,
        retained_link_inputs=contract['retained_link_inputs'],adapter_compile_argv=argv,
        adapter_recipe_origin='retained actual parent Ninja rule; explicit C++20 on new host compiles',
        include_mappings=mappings,selected_image_sha256=parent['parent_image_sha256']+[parent['normal_CU_image_sha256']],
        candidate_symbol=cu['symbol'],candidate_object_sha256=cu['object_sha256'],
        candidate_image_sha256=cu['image_sha256'],candidate_function_sha256=cu['ISA']['code_sha256'],
        sentinel_image_sha256=numeric['roles']['WGP_sentinel']['image_sha256'],
        source_changes={n:sha(payload[n]) for n in source_changes},
        selected_parent_contract_inverse_exact=same,
        complete_CPP_and_header_inverse_required=True,expected_actual_CTests=13,
        semantic_seam_programs_per_mode=6,numerical_GPU_compilations=0,
        model_inference=False,normal_artifact_promoted=False,future_grant=False)
    payload['input-contract.json']=(json.dumps(c,indent=2)+'\n').encode()
    payload['build-model.py']=b'''# SPDX-License-Identifier: MIT
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parent
sys.argv=[str(root/'tools/qualification/q8-generic-cu-model-build.py'),str(root)]
runpy.run_path(sys.argv[0],run_name='__main__')
'''
    rows={n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(payload.items())}
    payload['source-inputs.json']=(json.dumps(rows,indent=2)+'\n').encode()
    rows={n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(payload.items())}
    package=H/'package';package.mkdir()
    for n,b in payload.items():
        path=package/'inputs'/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
    (package/'workspace-inputs.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (package/'workspace.tar.gz').open('xb') as output:
        with gzip.GzipFile(fileobj=output,mode='wb',filename='',mtime=0) as z:
            with tarfile.open(fileobj=z,mode='w',format=tarfile.PAX_FORMAT) as t:
                for n,b in sorted(payload.items()):
                    info=tarfile.TarInfo(n);info.size=len(b);info.mode=0o644;t.addfile(info,io.BytesIO(b))
    # Protect every original linked input during live admission and compilation.
    tree=ast.parse(controller);node=next(n for n in tree.body if isinstance(n,ast.Assign) and
        any(isinstance(t,ast.Name) and t.id=='INSTALLED' for t in n.targets))
    installed=ast.literal_eval(node.value)
    installed+=list(row['path'] for row in contract['retained_link_inputs'] if row['path'] not in installed)
    lines=controller.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(installed)+'\n']
    (H/'build-controller.py').write_text(''.join(lines))
    spec=importlib.util.spec_from_file_location('keeper',H/'build-controller.py')
    k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
    p=copy.deepcopy(before);p.update(schema='synapse-lie.q8-compatible-model-build.v1',label=LABEL,
        test_fixture_only_not_admission=True,authorization='CPU-only method fixture; not admission')
    by_path={row['path']:row for row in before['installed_files']}
    for row in contract['retained_link_inputs']:by_path[row['path']]=row
    p['installed_files']=[by_path[name] for name in installed]
    for name in k.STAGED:
        path=package/name if name.startswith('workspace') else H/name
        p['local_inputs'][name]=str(path.relative_to(R));p['staged_sha256'][name]=sha(path.read_bytes());p['staged_sizes'][name]=path.stat().st_size
    p['runner_source_sha256']=sha((H/'build-controller.py').read_bytes());k.validate(p)
    (H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
    report=dict(passed=True,archive_sha256=sha((package/'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package/'workspace-inputs.json').read_bytes()),files=len(rows),
        bytes=sum(x['bytes'] for x in rows.values()),source_changes=c['source_changes'],
        numerical_GPU_compilations=0,GPU_used=False,model_inference=False,future_grant=False)
    (H/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
