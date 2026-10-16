#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit actual checked-root bindings without executing HIP or model code."""
import hashlib,json,re,subprocess
from pathlib import Path

def span(s,signature):
    a=s.index(signature);b=s.index('{',a)+1;at=b;depth=1
    while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
    return a,at

def remove(s,signature):
    a,b=span(s,signature);return s[:a]+s[b:]
def body(s,signature):
    a,b=span(s,signature);return s[a:b]
def normalized(s):return re.sub(r'\n{3,}','\n\n',s)
def original(name):return subprocess.check_output(['git','show','1e949412:'+name],text=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    manifest=json.loads(Path('adapters/gufo-state/checked-roots-owned-edits.json').read_text())
    ref=Path('.deps/gufo-state-access-refactor-e-provider-r43-20261016')
    edits={e['path']:e for e in manifest['edits']}
    for e in edits.values():assert (ref/e['path']).read_text()==e['old']
    e=edits['src/models/qwen38_flash_next/engine.cpp'];old,new=e['old'],e['new']
    ctor=body(new,'Session::Session(');old_ctor=body(old,'Session::Session(')
    assert ctor[:ctor.index('  static const lie_release_step steps[]')]==old_ctor[:old_ctor.index('  logits_.resize')]
    assert ctor[ctor.index('  logits_.resize'):]==old_ctor[old_ctor.index('  logits_.resize'):]
    current=new.replace(ctor,old_ctor).replace('#include "lie/checked_release.hpp"\n','',1)
    for signature in ['Model::Model()','bool Model::LieClose(','bool Session::LieClose(']:current=remove(current,signature)
    assert normalized(current)==normalized(old),'unaccounted engine numerical/control change'
    e=edits['src/models/qwen38_flash_next/kernels/rocm/device_model.cpp']
    current=remove(e['new'],'bool DeviceModel::LieCloseResources(').replace('if(!LieCloseResources(&error)) {','if(!lie::hip_resources::Close(&resources_,&error)) {',1)
    assert normalized(current)==normalized(e['old'])
    e=edits['src/models/qwen/vision/device_input.hip']
    assert e['old'][:e['old'].index('bool DeviceInput::LieCloseStorage(')]==e['new'][:e['new'].index('bool DeviceInput::LieCloseStorage(')]
    assert e['old'][e['old'].index('void DeviceInput::Configure'):]==e['new'][e['new'].index('void DeviceInput::Configure'):]
    for path in ['src/models/glm53/executor.c']:
        old=original(path);new=Path(path).read_text()
        for signature in ['lie_status lie_sequence_create(','lie_status lie_sequence_close(']:new=new.replace(body(new,signature),body(old,signature),1)
        assert new==old,path
    old=original('src/models/glm53/session_open.c');new=Path('src/models/glm53/session_open.c').read_text()
    signature='static lie_status session_open_mode('
    assert body(old,signature).split('    if(status!=LIE_OK) {')[0]==body(new,signature).split('    if(status!=LIE_OK) {')[0]
    for signature in ['lie_status lie_glm53_session_close(',signature]:new=new.replace(body(new,signature),body(old,signature),1)
    assert new==old,'unaccounted GLM session change'
    path='src/models/glm53/gpu.hip.cpp';old=original(path);new=Path(path).read_text();boundary='extern "C" lie_status lie_glm53_gpu_alloc('
    assert old[old.index(boundary):]==new[new.index(boundary):],'GLM allocation/numerical changes'
    assert body(old,'static lie_status owned(')==body(new,'static lie_status owned('),'GLM hot-path guard changed'
    gpu_close=body(new,'extern "C" lie_status lie_glm53_gpu_close(')
    assert gpu_close.index('lie_release_plan_run(')<gpu_close.index('std::free(g)')
    assert 'if(status!=LIE_OK)return status;' in gpu_close
    report={'passed':True,'Qwen_engine_forward_and_control_unchanged':True,'Qwen_device_weight_upload_unchanged':True,'Qwen_vision_numerics_and_configuration_unchanged':True,'GLM_numerical_allocation_transfer_and_launch_suffix_unchanged':True,'GLM_hot_path_owned_guard_byte_identical':True,'GLM_session_allocation_plans_unchanged':True,'GPU_execution':False,'performance_assessed':False}
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
