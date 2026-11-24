# SPDX-License-Identifier: MIT
"""Package a source-bound normal build locally; never stage or admit it."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
LABEL='lie-q8-weight-hint-normal-build-20261107-r874'
SCHEMA='synapse-lie.q8-weight-hint-normal-build.v1'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def workspace(name):
    h=E/name;p=read(h/'masked-build-plan.json')
    return h/p['label']/'workspace', '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']+'/workspace'


assert not(H/'workspace-export.json').exists()
q=E/'r873-q8-weight-hint-build-intake'
intake=read(q/'intake.json');adapter=read(q/'adapter-recipe.json')
assert intake['passed'] and adapter['passed'] and not intake['remote_access']
for name,pin in intake['source_sha256'].items():
    if name=='tools/qualification/q8_cu_normal/CMakeLists.txt':continue
    assert sha(R/name)==pin,name
executed=read(E/'r872-q8-weight-hint-normal-source/actual-host-2/host-checks.json')
assert executed['passed']
for name,pin in executed['source_sha256'].items():assert sha(R/name)==pin,name
p757,r757=workspace('r757-q8-cu-normal-build-r6')
p790,r790=workspace('r790-mtp-matrix-views-normal-build-r2')
p866,r866=workspace('r866-mini-context-server-build')
p868,r868=workspace('r868-q8-weight-hint-symmetric-build')
p860,r860=workspace('r860-q8-weight-cache-hint-finish')
base=read(p757/'build-receipt.json');parent=read(p790/'build-receipt.json')
assert base['passed'] and parent['passed'] and parent['all39_GPU_images_exact']
model=p790/parent['archive']['path'];assert sha(model)==parent['archive']['sha256']
runtime_remote=parent['link_commands']['bench']['cwd']
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run'
r718=remote+'/lie-attention-tagged-normal-build-20261105-r718-r2/workspace'
prefixes=[(r757,p757),(r790,p790),(r866,p866),(r718,R)]


def local(path):
    found=[base/Path(path).relative_to(prefix) for prefix,base in prefixes
           if path.startswith(prefix+'/')]
    assert len(found)==1 and found[0].is_file(),path
    return found[0]


refs=set()
for recipe in parent['link_commands'].values():
    for arg in recipe['argv']:
        if not arg.startswith('-') and arg.endswith(('.a','.o')):
            refs.add(arg if arg.startswith('/') else str(Path(recipe['cwd'])/arg))
refs.add(intake['qualified_HTTP_response_remote_path'])
pins={name:dict(path=name,bytes=local(name).stat().st_size,sha256=sha(local(name)))for name in sorted(refs)}
archives={}
for role in ('core','matrix'):
    row=base['archives'][role];name=r757+'/'+row['path']
    assert pins[name]['sha256']==row['sha256'];archives[role]=pins[name]
name=r790+'/'+parent['archive']['path'];archives['model']=pins[name]
name=runtime_remote+'/liblie_gufo.a';archives['adapter']=pins[name]
http=pins[intake['qualified_HTTP_response_remote_path']]
assert http['sha256']==intake['HTTP_response_sha256']
audit=read(p860/'build/build-receipt.json')['numerical_audit']['roles']['candidate']
reference=p868/'build/bound-images/co00.hsaco'
assert sha(reference)==audit['image_sha256']=='11f5bfe778970184722205bdc64369d2f4110db557618efeafdbc06f5dee9a04'
assert sha(q/'expected-executor.cpp')==intake['expected_executor_sha256']
mapping={}


def tree(directory,prefix):
    directory=directory.resolve()
    for p in directory.rglob('*'):
        rel=p.relative_to(directory)
        if set(rel.parts)&{'.git','.agents','.codex','.aws','__pycache__','.venv','node_modules'}:continue
        if p.is_file()and not p.is_symlink()and p.suffix not in{
            '.pyc','.o','.a','.so','.hsaco','.png','.jpg','.gif','.pdf','.gz','.zst','.bin'}:
            assert p.stat().st_size<=32*1024**2,p
            mapping[str(Path(prefix)/rel)]=p


for name in ('cmake','include','src','adapters','kernels','tests','tools/qualification','patches'):
    tree(R/name,name)
for p in(R/'third_party').glob('*.json'):mapping[str(p.relative_to(R))]=p
for name in ('third_party/gufo','third_party/ryu','.deps/gufo-f783fedb'):tree(R/name,name)
tree(E/'r790-mtp-matrix-views-normal-build-r2/package-inputs/vendor-selected','vendor-selected')
mapping['vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp']=q/'expected-executor.cpp'
for name in ('LICENSE','CMakeLists.txt','third_party/gufo-NOTICE','config/q2-prefill-chunks-source.json'):
    mapping[name]=R/name
mapping.update({'build-normal.py':H/'build-normal.py','qualified-hint.hsaco':reference})
identity='''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
set(LIE_QWEN_Q2_FORMATS ON)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
include("${REPOSITORY}/cmake/provider/Source.cmake")
lie_qwen_numerical_identity(ON identity)
file(WRITE "${OUTPUT}" "${identity}\\n")
'''
(H/'provider-identity.cmake').write_text(identity)
mapping['provider-identity.cmake']=H/'provider-identity.cmake'
c=dict(retained_link_inputs=list(pins.values()),archives=archives,link_commands=parent['link_commands'],
    HTTP_response=http,original38_image_sha256=base['parent_image_sha256'],
    expected_executor_sha256=intake['expected_executor_sha256'],
    qualified_executor_recipe=dict(argv=parent['normal_executor_compile_command']['argv'],workspace=r790),
    adapter_argv_template=adapter['normal_argv_template'],adapter_executed_recipe_sha256=sha(q/'adapter-recipe.json'),
    qualified_hint_image_sha256=sha(reference),hint_symbol=audit['ISA']['symbol'],
    qualified_hint_function_bytes=audit['ISA']['byte_size'],qualified_hint_function_sha256=audit['ISA']['code_sha256'],
    qualified_hint_descriptor=audit['descriptor'],
    expected_changed_members=dict(model=['executor.cpp.o','q8-cu-mode-bound.o','qwen_q8_cu_policy.c.o'],
        core=['qwen_kernel_plan.c.o'],matrix=['qwen_kernel_plan.c.o'],adapter=['gufo.cpp.o']),
    shared_bench_server_captured=True,one_numerical_HIP_unit=True,native_numerical_recompile=False,
    current_MTP_views_and_HTTP_response_preserved=True,normal_artifact_promoted=False,GPU_used=False,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_sha256={n:sha(p)for n,p in mapping.items()if p.suffix in('.c','.h','.hpp','.cpp','.cmake','.hip','.inc','.py')},
    source_inventory_sha256={n:sha(p)for n,p in mapping.items()},future_grant=False)
assert len(c['original38_image_sha256'])==38
(H/'contract.json').write_text(json.dumps(c,indent=2)+'\n')
package=H/'package';package.mkdir()
data={n:p.read_bytes()for n,p in mapping.items()};data['contract.json']=(H/'contract.json').read_bytes()
inventory={n:dict(bytes=len(bits),sha256=hashlib.sha256(bits).hexdigest())for n,bits in sorted(data.items())}
assert len(inventory)<20000 and sum(x['bytes']for x in inventory.values())<256*1024**2
with tarfile.open(package/'workspace.tar.gz','w:gz')as output:
    for name,bits in sorted(data.items()):
        info=tarfile.TarInfo(name);info.size=len(bits);info.mode=0o400
        output.addfile(info,io.BytesIO(bits))
(package/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
O=E/'r866-mini-context-server-build';fixture=read(O/'validation-fixture.json')
old_label=fixture['label'];old_schema=fixture['schema']
sdk={p['path']:p for p in fixture['installed_files']}
for name,pin in pins.items():
    if name in sdk:assert sdk[name]==pin,name
    sdk[name]=pin
for name in ('build-controller.py','owned-build-helpers.py','helper-preservation.json','build-case.py',
             'launch-build.py','drive-build.py','external-build-check.py','collect-build.py','safe-extraction.py',
             'observe-live.py','test-build-method.py'):
    source=(O/name).read_text().replace(old_label,LABEL).replace(old_schema,SCHEMA)
    if name=='build-case.py':source=source.replace('build-server.py','build-normal.py')
    if name=='build-controller.py':
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign)and
            any(isinstance(t,ast.Name)and t.id=='INSTALLED'for t in n.targets))
        lines=source.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(sorted(sdk))+'\n'];source=''.join(lines)
    (H/name).write_text(source)
assert (H/'build-review.py').is_file()
fixture.update(label=LABEL,schema=SCHEMA,installed_files=[sdk[n]for n in sorted(sdk)],
    source_commit=c['source_commit'],source_has_frozen_uncommitted_qualification_updates=True,
    authorization='Standing owner authorization for .157 optimizations, FD/port waiver and CPU100C. Local preparation only: no stage or build until R871 retirement and a new actual predecessor-bound freeze.',
    test_fixture_only_not_admission=True)
for name in fixture['local_inputs']:
    p=H/('package/'+name if name.startswith('workspace')else name)
    fixture['local_inputs'][name]=str(p.relative_to(R));fixture['staged_sha256'][name]=sha(p);fixture['staged_sizes'][name]=p.stat().st_size
fixture['runner_source_sha256']=sha(H/'build-controller.py')
fixture['local_source_inventory_sha256']=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
(H/'validation-fixture.json').write_text(json.dumps(fixture,indent=2)+'\n')
out=dict(passed=True,GPU_used=False,remote_access=False,actual_build=False,frozen_GPU_plan=False,
    files=len(inventory),input_bytes=sum(x['bytes']for x in inventory.values()),
    package_sha256=sha(package/'workspace.tar.gz'),manifest_sha256=sha(package/'workspace-inputs.json'),
    expected_executor_sha256=c['expected_executor_sha256'],reference_hint_image_sha256=sha(reference),
    retained_link_inputs=len(pins),SDK_pins=len(sdk),source_commit=c['source_commit'],
    method_source_sha256={n:sha(H/n)for n in('build-normal.py','build-review.py','prepare.py','provider-identity.cmake')},
    actual_CMake_CTest=False,actual_normal_GPU_route=False,future_grant=False)
(H/'workspace-export.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
