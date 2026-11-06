# SPDX-License-Identifier: MIT
"""Package an exact-object masked client link; this preparation is not admission."""
import ast
import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent/'r830-indexer-word-build'
LABEL = 'lie-indexer-word-client-link-20261107-r835'
read = lambda p: json.loads(p.read_bytes())
sha = lambda b: hashlib.sha256(b).hexdigest()


def main():
    assert not (H/'preparation.json').exists()
    preparation = read(H.parent/'r833-indexer-word-launch/analysis.json')
    assert preparation['passed'] and not preparation['GPU_used']
    for name, digest in preparation['source_sha256'].items():
        current=(R/name).read_bytes()
        if name=='tools/qualification/indexer_word_operator/CMakeLists.txt':
            anchor='target_compile_options(lie-indexer-word-qualify PRIVATE -fno-fast-math -ffp-contract=off)\n'
            addition='target_compile_definitions(lie-indexer-word-qualify PRIVATE\n  \"$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>\")\n'
            previous=(H.parent/'r834-indexer-word-client-link/package/inputs'/name).read_bytes()
            assert sha(previous)==digest
            assert previous.count(anchor.encode())==1
            assert current==previous.replace(anchor.encode(),(anchor+addition).encode(),1)
        else:assert sha(current)==digest,name
    for name in ['build-controller.py', 'launch-build.py', 'drive-build.py',
                 'collect-build.py', 'external-build-check.py', 'safe-extraction.py',
                 'test-build-method.py', 'build-case.py', 'owned-build-helpers.py', 'helper-preservation.json']:
        text = (OLD/name).read_text()
        if name in ('build-controller.py', 'external-build-check.py'):
            assert text.count('lie-indexer-word-build-20261106-r830') == 1
            text = text.replace('lie-indexer-word-build-20261106-r830', LABEL)
        if name == 'build-controller.py':
            assert text.count('synapse-lie.indexer-word-build.v1') == 1
            text = text.replace('synapse-lie.indexer-word-build.v1', 'synapse-lie.indexer-word-client-link.v1')
        (H/name).write_text(text)
    helper = (H/'owned-build-helpers.py').read_text()
    bodies = {n.name: sha(''.join(helper.splitlines(keepends=True)[n.lineno-1:n.end_lineno]).encode())
        for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef)}
    assert bodies == read(OLD/'helper-preservation.json')['exact_function_bodies']
    # Package only this repository's headers/source and exact retained objects.
    names = ['LICENSE', 'third_party/gufo-NOTICE', 'third_party/gufo-LICENSE',
        'src/models/qwen_indexer.c', 'src/models/qwen_indexer_pair.c', 'src/models/qwen_launch.c',
        'kernels/hip/qwen_flash/indexer.hpp', 'kernels/hip/qwen_flash/indexer_query_pair.hip',
        'kernels/hip/qwen_flash/indexer_float_carry.hip',
        'tools/qualification/indexer-query-pair-gpu.cpp', 'tools/qualification/indexer-query-pair.h',
        'tools/qualification/indexer-reuse-graph.h', 'tools/qualification/capture-loaded-hip-code.hpp',
        'tools/qualification/review-indexer-query-pair.py', 'tools/qualification/review-indexer-float-carry.py',
        'tools/qualification/prove-indexer-query-pair.py', 'tools/qualification/test-indexer-query-pair-review.py',
        'tools/qualification/amdgpu_function_isa.py', 'tools/qualification/hip_codeobjects.py',
        'tools/qualification/indexer_word_operator/CMakeLists.txt']
    names += [str(p.relative_to(R)) for p in (R/'include/lie').glob('*.h')]
    names += [str(p.relative_to(R)) for p in (R/'tools/qualification').glob('*indexer-word*') if p.is_file()]
    payloads = {n:(R/n).read_bytes() for n in sorted(set(names))}
    objects = {
        'native': R/'build/q2-indexer-query-reuse8-r514/method/native-indexer.hip.o',
        'scorer': R/'build/q2-indexer-query-reuse8-r514/selected-indexer_float_carry.hip.o',
        'candidate': OLD/'lie-indexer-word-build-20261106-r830/workspace/build/candidate.o'}
    images = {
        'parent': R/'build/q2-indexer-query-reuse8-r514/expected-parent.hsaco',
        'carry': R/'build/q2-indexer-query-reuse8-r514/images-selected_four/co00.hsaco',
        'candidate': H.parent/'r832-indexer-word-static-audit-complete/numerical-images/candidate-images/co00.hsaco'}
    for role, source in objects.items():
        payloads['inputs/'+role+'.o'] = source.read_bytes()
    contract = dict(objects={role:sha(p.read_bytes()) for role,p in objects.items()},
        numerical_objects_recompiled=False, sentinel_linked=False,
        original_object_paths={role:str(p.relative_to(R)) for role,p in objects.items()})
    for role, source in images.items():
        payloads['inputs/expected-'+role+'.hsaco'] = source.read_bytes()
    payloads['input-contract.json'] = (json.dumps(contract, indent=2)+'\n').encode()
    payloads['build-ssm.py'] = b'''# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('word_link',root/'tools/qualification/indexer-word-operator-link.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.link(root)
'''
    inventory = {n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(payloads.items())}
    payloads['source-inputs.json'] = (json.dumps(inventory, indent=2)+'\n').encode()
    inventory = {n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(payloads.items())}
    package = H/'package'
    package.mkdir(exist_ok=False)
    for name, body in payloads.items():
        p = package/'inputs'/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    (package/'workspace-inputs.json').write_text(json.dumps(inventory, indent=2)+'\n')
    with (package/'workspace.tar.gz').open('xb') as stream:
        with gzip.GzipFile(fileobj=stream, mode='wb', filename='', mtime=0) as zipped:
            with tarfile.open(fileobj=zipped,mode='w',format=tarfile.PAX_FORMAT) as archive:
                for name,body in sorted(payloads.items()):
                    info=tarfile.TarInfo(name);info.size=len(body);info.mode=0o644
                    archive.addfile(info,io.BytesIO(body))
    plan=copy.deepcopy(read(OLD/'masked-build-plan.json'))
    plan.update(schema='synapse-lie.indexer-word-client-link.v1',label=LABEL,
        test_fixture_only_not_admission=True, authorization='Local method fixture only;not admission')
    spec=importlib.util.spec_from_file_location('word_keeper',H/'build-controller.py')
    keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    for name in keeper.STAGED:
        p=package/name if name.startswith('workspace') else H/name
        plan['local_inputs'][name]=str(p.relative_to(R));plan['staged_sizes'][name]=p.stat().st_size
        plan['staged_sha256'][name]=sha(p.read_bytes())
    plan['runner_source_sha256']=sha((H/'build-controller.py').read_bytes())
    plan['local_source_inventory_sha256']=sha((package/'workspace-inputs.json').read_bytes())
    keeper.validate(plan)
    (H/'validation-fixture.json').write_text(json.dumps(plan,indent=2)+'\n')
    result=dict(passed=True,files=len(inventory),bytes=sum(v['bytes'] for v in inventory.values()),
        archive_sha256=sha((package/'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package/'workspace-inputs.json').read_bytes()),
        exact_lifecycle_helpers=len(bodies),native_control_recompiled=False,
        numerical_objects_recompiled=False,GPU_used=False,remote_stage=False,future_grant=False)
    (H/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':main()
