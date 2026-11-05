# SPDX-License-Identifier: MIT
"""CPU-only negative controls for the masked build transport and scope."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile

H = Path(__file__).resolve().parent
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

controller = load('masked_build_controller', H / 'build-controller.py')
worker = load('masked_build_worker', H / 'build-case.py')
plan = json.loads((H / 'masked-build-plan.json').read_bytes())
controller.validate(plan)
refused = 0
def reject(call):
    global refused
    try:
        call()
    except (AssertionError, ValueError, TypeError, KeyError, tarfile.TarError, EOFError, FileExistsError):
        refused += 1
    else:
        raise AssertionError('Invalid masked-build input accepted')

changes = {'label':'other', 'schema':'other', 'GPU_masked':False,
    'model_inference':True, 'model_payload_access':True, 'remote_installation':True,
    'normal_artifact_promoted':True, 'future_grant':True,
    'leases':['new-lock'], 'ports':[8000], 'cpu_limit_mc':100001,
    'whole_seconds':2401, 'build_seconds':1801, 'review_seconds':301,
    'min_memory_available_kib':0, 'runtime_min_memory_available_kib':0,
    'min_disk_free_bytes':0, 'boot_id':'other', 'registry_path':'/tmp/other',
    'model_assets':{}, 'installed_files':[]}
for key, value in changes.items():
    bad = copy.deepcopy(plan)
    bad[key] = value
    reject(lambda: controller.validate(bad))
for field in ('local_inputs', 'staged_sha256', 'staged_sizes'):
    bad = copy.deepcopy(plan)
    bad[field].pop('build-case.py')
    reject(lambda: controller.validate(bad))
for value in ('', '0'*63, 'G'*64):
    bad=copy.deepcopy(plan);bad['staged_sha256']['build-case.py']=value
    reject(lambda: controller.validate(bad))
for value in (0, 1024**3+1, True):
    bad=copy.deepcopy(plan);bad['staged_sizes']['build-case.py']=value
    reject(lambda: controller.validate(bad))
bad=copy.deepcopy(plan);bad['installed_files'][0]=bad['installed_files'][1]
reject(lambda: controller.validate(bad))

def tar_bytes(rows):
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode='w') as archive:
        for name, payload, kind in rows:
            info=tarfile.TarInfo(name)
            info.size=len(payload);info.type=kind
            archive.addfile(info,io.BytesIO(payload))
    data.seek(0)
    return data

rows=[(name,b'fixed source input',tarfile.REGTYPE) for name in sorted(controller.STAGED)]
small=copy.deepcopy(plan)
small['staged_sizes']={name:len(raw) for name,raw,_ in rows}
small['staged_sha256']={name:hashlib.sha256(raw).hexdigest() for name,raw,_ in rows}
with tempfile.TemporaryDirectory(prefix='lie-masked-build-method-') as temporary:
    root=Path(temporary)
    good=root/'stage-good';good.mkdir()
    controller.stage(good,small,tar_bytes(rows))
    assert {p.name for p in good.iterdir()} == controller.STAGED
    variants=[rows[:-1],rows+[rows[0]],
        [('../escape',b'x',tarfile.REGTYPE)]+rows[1:],
        [(rows[0][0],rows[0][1],tarfile.SYMTYPE)]+rows[1:],
        [(rows[0][0],b'changed',tarfile.REGTYPE)]+rows[1:]]
    for index, variant in enumerate(variants):
        destination=root/('stage-bad-'+str(index));destination.mkdir()
        reject(lambda:controller.stage(destination,small,tar_bytes(variant)))
    payload=b'bounded owned source'
    manifest={'src/input.c':dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())}
    path=root/'workspace.gz'
    with tarfile.open(path,'w:gz') as archive:
        info=tarfile.TarInfo('src/input.c');info.size=len(payload)
        archive.addfile(info,io.BytesIO(payload))
    worker.unpack(path,manifest,root/'workspace')
    assert (root/'workspace/src/input.c').read_bytes()==payload
    for index, name in enumerate(['/absolute','../escape','a/../b','.git/config','.aws/credentials','.agents/skill','src/line\nfile']):
        bad={name:next(iter(manifest.values()))}
        reject(lambda:worker.unpack(path,bad,root/('workspace-bad-'+str(index))))
    for index, value in enumerate([True,-1,128*1024**2+1]):
        bad=copy.deepcopy(manifest);bad['src/input.c']['bytes']=value
        reject(lambda:worker.unpack(path,bad,root/('workspace-size-'+str(index))))
    bad=copy.deepcopy(manifest);bad['src/input.c']['sha256']='0'*64
    reject(lambda:worker.unpack(path,bad,root/'workspace-hash'))
    reject(lambda:worker.unpack(path,manifest,root/'workspace'))

preserved=json.loads((H/'helper-preservation.json').read_bytes())
source=(H/'owned-build-helpers.py').read_text()
for node in ast.parse(source).body:
    if isinstance(node,ast.FunctionDef):
        body=''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
        assert hashlib.sha256(body.encode()).hexdigest()==preserved['exact_function_bodies'][node.name]
assert controller.HELPER_SOURCE==source
result=dict(passed=True,CPU_only=True,new_GPU_work=False,
    refused_mutations=refused,positive_stage_and_workspace_extraction=True,
    exact_reused_lifecycle_helpers=18,
    source_sha256={name:hashlib.sha256((H/name).read_bytes()).hexdigest() for name in
        ['build-controller.py','build-controller-base.py','build-case.py','build-review.py','owned-build-helpers.py','test-build-method.py']})
(H/'masked-build-method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
