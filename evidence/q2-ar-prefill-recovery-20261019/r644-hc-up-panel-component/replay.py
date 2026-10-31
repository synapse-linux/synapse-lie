# SPDX-License-Identifier: MIT
"""Exact frozen CPU review using read-only mapping of remote logical paths."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import types
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=json.loads((H/'window-plan.json').read_bytes());want=(H/'window-plan.sha256').read_text().strip()
assert sha(H/'window-plan.json')==want
v=json.loads((H/'verification.json').read_bytes());assert v['passed'] and v['external_passed']
r=H/p['label'];logical_root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
strong=json.loads((r/'strong-closure.json').read_bytes());release=json.loads((r/'release.json').read_bytes())
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==0
assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0) for i,c in enumerate(p['cases'])]
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256'] and release['future_grant'] is False
def inventory():
    for name,want_hash in strong['artifact_hashes'].items():assert sha(r/name)==want_hash,name
class ReadOnlyMappedPath(type(Path())):
    def physical(self):
        path=Path(str(self))
        return r/path.relative_to(logical_root) if path.is_relative_to(logical_root) else path
    def open(self,mode='r',*args,**kwargs):
        if mode not in ('r','rb','rt'):raise ValueError('Replay artifacts are read-only')
        return self.physical().open(mode,*args,**kwargs)
    def stat(self,*args,**kwargs):return self.physical().stat(*args,**kwargs)
    def exists(self,*args,**kwargs):return self.physical().exists(*args,**kwargs)
def mapped_gzip_open(path,*args,**kwargs):
    mode=args[0] if args else kwargs.get('mode','rb')
    if mode not in ('r','rb','rt'):raise ValueError('Replay gzip input is read-only')
    return gzip.open(ReadOnlyMappedPath(path).physical(),*args,**kwargs)
class MappingLoader:
    def __init__(self,loader):self.original=loader
    def __getattr__(self,key):return getattr(self.original,key)
    def create_module(self,spec):return self.original.create_module(spec)
    def exec_module(self,module):
        self.original.exec_module(module)
        # Bind filesystem access only after the unchanged loader has executed
        # the exact hash-verified source. No numerical function is replaced.
        module.Path=ReadOnlyMappedPath
        module.gzip=types.SimpleNamespace(open=mapped_gzip_open)
class MappingUtil:
    module_from_spec=staticmethod(importlib.util.module_from_spec)
    @staticmethod
    def spec_from_file_location(name,path,*args,**kwargs):
        assert Path(str(path))==logical_root/'panel-up/review-hc-up-panel.py'
        spec=importlib.util.spec_from_file_location(name,ReadOnlyMappedPath(path).physical(),*args,**kwargs)
        spec.loader=MappingLoader(spec.loader);return spec
inventory()
source=r/'review-hc-up-panel-window.py';assert sha(source)==p['staged_sha256'][source.name]
spec=importlib.util.spec_from_file_location('exact_frozen_panel_window',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.Path=ReadOnlyMappedPath;m.importlib=types.SimpleNamespace(util=MappingUtil)
actual=m.check(ReadOnlyMappedPath(logical_root),want)
saved=json.loads((r/'independent-review.json').read_bytes());assert actual==saved,'Frozen reviewer result differs'
assert actual['component']['numerical_records']==35 and actual['component']['full_array_pairs']==121
assert actual['component']['FP64_witnesses']==560 and actual['all_three_complete_loaded_images_exact']
inventory()
result=dict(passed=True,saved_review_exactly_reproduced=True,frozen_reviewer_changed=False,
    actual_CPU_replay=True,GPU_used=False,model_inference=False,model_performance_assessed=False,
    operator_performance_assessed=True,artifact_hashes_verified=len(strong['artifact_hashes']),
    saved_artifact_hashes_reverified_after_replay=True,reviewer_sha256=sha(source),
    plan_sha256=want,strong_sha256=v['strong_sha256'],numerical_records=35,full_array_pairs=121,
    FP64_witnesses=560,all_three_complete_loaded_images_exact=True,
    read_only_path_mapping='Only logical remote file/import/gzip paths map to their hash-verified collected files; source/assertions/numerical code and saved result unchanged',
    future_grant=False)
with (H/'independent-exact-CPU-replay.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
