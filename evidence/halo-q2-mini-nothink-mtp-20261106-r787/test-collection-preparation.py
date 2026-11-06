# SPDX-License-Identifier: MIT
"""CPU fixtures for archive boundaries and independent time/counter arithmetic."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile

H=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


collector=load('prepared_mini_collector',H/'collect.py')
summary=load('prepared_mini_summary',H/'make-summary.py')
tree=ast.parse((H/'collect.py').read_bytes())
remote_sources=[]
for function in (node for node in tree.body if isinstance(node,ast.FunctionDef)and node.name in ('metadata','main')):
    assignments=[node for node in function.body if isinstance(node,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='source'for t in node.targets)]
    assert len(assignments)==1
    value=eval(compile(ast.Expression(assignments[0].value),'<collector-remote-source>','eval'),
        dict(plan={'label':'synthetic-fixture'},want='0'*64,meta={'synthetic':True}))
    compile(value,'<collector-'+function.name+'-remote>','exec')
    remote_sources.append(function.name)
assert set(remote_sources)=={'metadata','main'}
limits=dict(per_file_bytes=1024,uncompressed_bytes=2048)
root=tarfile.TarInfo('fixture');root.type=tarfile.DIRTYPE
assert collector.validate_member(root,'fixture',set(),0,limits)[1]==0
regular=tarfile.TarInfo('fixture/nested/result.json');regular.size=100
assert collector.validate_member(regular,'fixture',set(),0,limits)[1]==100
refused=[]
for name,value,seen,total in [
    ('absolute','/fixture/result.json',set(),0),
    ('foreign','foreign/result.json',set(),0),
    ('traversal','fixture/../foreign',set(),0),
    ('duplicate','fixture/nested/result.json',{'fixture/nested/result.json'},0),
    ('total','fixture/nested/result.json',set(),2000),
    ('root_file','fixture',set(),0)]:
    item=copy.copy(regular);item.name=value
    try:collector.validate_member(item,'fixture',seen,total,limits)
    except ValueError:refused.append(name)
    else:raise AssertionError('Unsafe archive accepted: '+name)
for name,kind,size in [('symlink',tarfile.SYMTYPE,0),('hardlink',tarfile.LNKTYPE,0),
    ('device',tarfile.CHRTYPE,0),('oversize',tarfile.REGTYPE,1025),('negative',tarfile.REGTYPE,-1),
    ('directory_payload',tarfile.DIRTYPE,1)]:
    item=copy.copy(regular);item.type=kind;item.size=size
    try:collector.validate_member(item,'fixture',set(),0,limits)
    except ValueError:refused.append(name)
    else:raise AssertionError('Unsafe archive accepted: '+name)
buffer=io.BytesIO()
payload=b'{"synthetic_original_reward":0}\n'
with tarfile.open(fileobj=buffer,mode='w')as archive:
    archive.addfile(root)
    item=tarfile.TarInfo('fixture/nested/result.json');item.size=len(payload)
    archive.addfile(item,io.BytesIO(payload))
with tempfile.TemporaryDirectory(prefix='mini-archive-fixture-')as temporary:
    base=Path(temporary);buffer.seek(0)
    extraction=collector.extract_archive(buffer,base,'fixture',limits)
    assert (base/'fixture/nested/result.json').read_bytes()==payload
    assert extraction==dict(headers=2,file_bytes=len(payload))
    buffer.seek(0)
    try:collector.extract_archive(buffer,base,'fixture',limits)
    except AssertionError:refused.append('existing_evidence_not_overwritten')
    else:raise AssertionError('Existing evidence overwritten')
    assert (base/'fixture/nested/result.json').read_bytes()==payload
before=dict(throughput={p:dict(calls=2,tokens=10,duration_ns=100,failed_calls=0)for p in ('prefill','decode')})
after=copy.deepcopy(before)
for p in ('prefill','decode'):after['throughput'][p].update(calls=5,tokens=30,duration_ns=2_000_000_100)
actual=summary.phase_deltas(before,after)
assert all(actual[p]['tokens_per_second']==10 for p in actual)
rate_refusals=[]
for name,key,value in [('backwards','tokens',9),('bool','calls',True),('float','duration_ns',2.0),
                       ('negative','failed_calls',-1),('zero_time','duration_ns',100)]:
    bad=copy.deepcopy(after);bad['throughput']['decode'][key]=value
    try:summary.phase_deltas(before,bad)
    except ValueError:rate_refusals.append(name)
    else:raise AssertionError('Malformed phase counter accepted: '+name)
out=dict(passed=True,GPU_used=False,real_current_task_data_read=False,actual_collection_executed=False,
    both_actual_remote_script_bodies_compile=remote_sources,
    archive_refusals=refused,counter_refusals=rate_refusals,
    actual_small_archive_roundtrip=True,
    source_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()for path in (H/'collect.py',H/'make-summary.py',Path(__file__))},
    collection_source_scope='Local companion only; frozen Mini/Harbor/server/keeper files unchanged')
(H/'collection-preparation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
