# SPDX-License-Identifier: MIT
"""Replay actual Mini receipts and reject re-bound unsafe retirement metadata."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

H=Path(__file__).resolve().parent;R=H.parents[2]
spec=importlib.util.spec_from_file_location('mini_predecessor',H/'predecessor.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
P=R/'evidence/halo-q2-mini-nothink-mtp-20261107-r867'
read=lambda p:json.loads(p.read_bytes())
plan=read(P/'window-plan.json');root=P/plan['label'];plan_sha=m.sha(P/'window-plan.json')
positive=m.bind_collected(P,plan['label'],plan_sha)
assert positive['original_operational_passed']is True
assert positive['live_process_absence_verified_by_this_CPU_function']is False
source=dict(plan=plan,strong=read(root/'strong-closure.json'),release=read(root/'release.json'),
    external=read(root/'external-check.json'),admission=read(root/'admission.json'),
    verified=read(P/'collection-verification.json'))
digest=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def rebound(value):
    # Recompute links so semantic defects reach the actual safety checks.
    p=digest(value['plan'])
    for n in ('strong','release','admission','verified'):value[n]['plan_sha256']=p
    s=digest(value['strong'])
    value['verified']['strong_sha256']=value['release']['strong_closure_sha256']=s
    r=digest(value['release'])
    value['verified']['release_sha256']=value['external']['release_sha256']=r
    value['external']['registry_tail']['receipt_sha256']=r
    value['external']['registry_tail']['strong_closure_sha256']=s
    return value,p,s,r


def check(value):
    v,p,s,r=rebound(value)
    return m.validate_receipts(v['plan'],p,v['strong'],s,v['release'],r,
        v['external'],v['admission'],v['verified'])


assert check(copy.deepcopy(source))['label']==plan['label']
bad=[]
for kind in ('verification','inventory','external','release_grant','strong_grant','tail_grant',
    'tail_label','boot','release_path','missing_scan','live_kfd','live_group','live_PID',
    'missing_group','containers','container_query','boolean_container_exit','changed_model','wrong_artifact_count',
    'boolean_count','zero_owned_start','boolean_supervisor','failed_preflight','boolean_preflight'):
    v=copy.deepcopy(source)
    if kind=='verification':v['verified']['passed']='true'
    if kind=='inventory':v['verified']['inventory_verified']=False
    if kind=='external':v['external']['passed']=False
    if kind=='release_grant':v['release']['future_grant']=True
    if kind=='strong_grant':v['strong']['future_grant']=True
    if kind=='tail_grant':v['external']['registry_tail']['future_grant']=True
    if kind=='tail_label':v['external']['registry_tail']['label']='other-owner'
    if kind=='boot':v['external']['registry_tail']['boot_id']='other-boot'
    if kind=='release_path':v['external']['registry_tail']['receipt']='/tmp/release.json'
    if kind=='missing_scan':v['external']['scans'].pop()
    if kind=='live_kfd':v['external']['scans'][0]['kfd']=[123]
    if kind=='live_group':v['external']['scans'][1]['groups'][next(iter(v['external']['scans'][1]['groups']))]=[123]
    if kind=='live_PID':v['external']['scans'][1]['owned_pids']=[123]
    if kind=='missing_group':v['strong']['scans'][0]['groups'].pop(next(iter(v['strong']['scans'][0]['groups'])))
    if kind=='containers':v['external']['owned_containers_remaining']=['own-not-retired']
    if kind=='container_query':v['external']['container_query_exit']=1
    if kind=='boolean_container_exit':v['external']['container_query_exit']=False
    if kind=='changed_model':v['external']['model_metadata_unchanged']=False
    if kind=='wrong_artifact_count':v['verified']['artifact_hashes_verified']-=1
    if kind=='boolean_count':v['verified']['artifact_hashes_verified']=True
    if kind=='zero_owned_start':v['strong']['owned_identities'][0]['start_ticks']=0
    if kind=='boolean_supervisor':v['admission']['supervisor_pid']=True
    if kind=='failed_preflight':v['admission']['masked_preflights_exit']=[0,1]
    if kind=='boolean_preflight':v['admission']['masked_preflights_exit']=[False,False]
    try:check(v)
    except (AssertionError,KeyError,TypeError,ValueError):bad.append(kind)
    else:raise AssertionError('Unsafe re-bound predecessor accepted: '+kind)
failed=copy.deepcopy(source)
failed['strong']['passed']=failed['release']['passed']=failed['verified']['original_operational_passed']=False
assert check(failed)['original_operational_passed']is False
with tempfile.TemporaryDirectory(prefix='lie-predecessor-wait-')as temporary:
    try:m.bind_collected(Path(temporary),'not-collected','0'*64)
    except m.NotReady:pass
    else:raise AssertionError('Missing local collection accepted')
with tempfile.TemporaryDirectory(prefix='lie-predecessor-exit-')as temporary:
    directory=Path(temporary);receipts=directory/plan['label'];receipts.mkdir()
    for name in('strong-closure.json','release.json','external-check.json','admission.json'):
        (receipts/name).write_bytes((root/name).read_bytes())
    for name in('window-plan.json','collection-verification.json'):
        (directory/name).write_bytes((P/name).read_bytes())
    for code in(False,True,1,'0',None):
        (receipts/'external-check-exit.json').write_text(json.dumps({'actual_exit_code':code}))
        try:m.bind_collected(directory,plan['label'],plan_sha)
        except (AssertionError,TypeError):pass
        else:raise AssertionError('Invalid external exit accepted: '+repr(code))
    (receipts/'external-check-exit.json').write_text(json.dumps({'actual_exit_code':0}))
    assert m.bind_collected(directory,plan['label'],plan_sha)['label']==plan['label']
out=dict(passed=True,CPU_only=True,GPU_used=False,remote_access=False,
    actual_collected_Mini_receipts_replayed=True,positive_reference_label=plan['label'],
    positive_reference_plan_sha256=plan_sha,refused_rebound_semantic_mutations=len(bad),mutation_names=bad,
    original_failed_quality_or_workload_not_relabelled=True,
    missing_collection_returns_wait_without_remote_action=True,
    noninteger_or_failed_external_exit_controls_refused=5,
    live_process_absence_proved=False,live_device_admission=False,
    source_sha256={n:m.sha(H/n)for n in('predecessor.py','test-predecessor.py')},future_grant=False)
(H/'predecessor-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
