# SPDX-License-Identifier: MIT
"""Resolve the selected native operator's archive dependencies without linking."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
sha=lambda raw:hashlib.sha256(raw).hexdigest()
contract_paths=list((H.parent/'r744-q8-cu-mode-model-build').glob('*/workspace/contract.json'))
assert len(contract_paths)==1
contract=json.loads(contract_paths[0].read_bytes())
archives={}
objects={}
definitions=defaultdict(list)
for name in ('libgufo_qwen38_flash_next.a','liblie_qwen_matrix.a'):
    p=ROOT/'build/attention-tagged-normal-r718'/name
    pinned=[x for x in contract['retained_link_inputs']if Path(x['path']).name==name]
    assert len(pinned)==1
    raw=p.read_bytes();assert len(raw)==pinned[0]['bytes'] and sha(raw)==pinned[0]['sha256']
    archives[name]=dict(path=str(p.relative_to(ROOT)),bytes=len(raw),sha256=sha(raw))
    text=subprocess.check_output(['nm','-A','-P','-g',str(p)],text=True)
    for row in text.splitlines():
        owner,symbol,kind,*_=row.split()
        item=objects.setdefault(owner,dict(defined=set(),undefined=set()))
        if kind=='U':item['undefined'].add(symbol)
        elif kind.isupper():
            item['defined'].add(symbol)
            if owner not in definitions[symbol]:definitions[symbol].append(owner)
roots=['lie_hip_qwen_f16_ssm','lie_qwen_ssm_lds_layout_plan','lie_qwen_f16_ssm_schedule_plan_make']
pending=roots.copy();selected=set();unresolved=set()
while pending:
    symbol=pending.pop()
    if any(symbol in objects[x]['defined']for x in selected):continue
    if symbol not in definitions:
        unresolved.add(symbol);continue
    owner=definitions[symbol][0]
    if owner not in selected:
        selected.add(owner);pending.extend(objects[owner]['undefined'])
expected_runtime={'__hipPopCallConfiguration','__hipPushCallConfiguration','__hipRegisterFatBinary',
    '__hipRegisterFunction','__hipUnregisterFatBinary','__stack_chk_fail','atexit',
    'hipGetLastError','hipLaunchKernel'}
assert unresolved==expected_runtime
entries=[]
for owner in sorted(selected):
    archive,member=owner[:-2].rsplit('[',1)
    raw=subprocess.check_output(['ar','p',archive,member])
    entries.append(dict(archive=str(Path(archive).relative_to(ROOT)),member=member,
        bytes=len(raw),sha256=sha(raw)))
assert len(entries)==11
assert {x['member']for x in entries if x['member'].endswith('.hip.o')}=={
    'activations.hip.o','f16_projection.hip.o','hc.hip.o','q8_stage.hip.o'}
result=dict(passed=True,roots=roots,archives=archives,selected_native_members=entries,
    unresolved_LIE_symbols=[],external_runtime_symbols=sorted(unresolved),
    actual_link_completed=False,HIP_compiled=False,GPU_tested=False,
    source_or_numerics_recompiled=False,static_archive_dependency_audit_only=True)
(H/'qualification-archive-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,selected_native_objects=len(entries),unresolved_LIE_symbols=0,actual_link_completed=False)))
