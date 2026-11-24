# SPDX-License-Identifier: MIT
"""Bind collected retirement receipts; live target revalidation remains mandatory."""
import hashlib
import json
from pathlib import Path


class NotReady(RuntimeError):
    pass


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validate_receipts(plan, plan_sha, strong, strong_sha, release, release_sha,
                      external, admission, verified):
    assert isinstance(plan_sha,str)and len(plan_sha)==64
    assert all(ch in '0123456789abcdef'for ch in plan_sha)
    label=plan['label']
    assert verified['passed']is True and verified['inventory_verified']is True
    assert verified['external_passed']is True and external['passed']is True
    assert verified['plan_sha256']==strong['plan_sha256']==release['plan_sha256']==admission['plan_sha256']==plan_sha
    assert verified['strong_sha256']==strong_sha==release['strong_closure_sha256']
    assert verified['release_sha256']==external['release_sha256']==release_sha
    assert strong['label']==release['label']==label
    assert strong['future_grant']is False and release['future_grant']is False
    assert plan['future_grant']is False and plan['lease_policy']=='owner-waived-five-fds'
    assert strong['lease_policy']==release['lease_policy']==admission['lease_policy']==plan['lease_policy']
    assert plan['leases']==[]and plan['ports']==[]
    assert type(strong['passed'])is bool and release['passed']is strong['passed']
    assert verified['original_operational_passed']is strong['passed']
    assert type(verified['artifact_hashes_verified'])is int
    assert verified['artifact_hashes_verified']==len(strong['artifact_hashes'])>0
    assert len(admission['masked_preflights_exit'])==2
    assert all(type(code)is int and code==0 for code in admission['masked_preflights_exit'])
    for key in ('supervisor_pid','supervisor_start_ticks'):
        assert type(admission[key])is int and admission[key]>0
    identities=strong['owned_identities'];assert identities
    for row in identities:
        for key in ('pid','start_ticks','process_group'):
            assert type(row[key])is int and row[key]>0
    groups={str(row['process_group'])for row in identities}
    for scans in (strong['scans'],external['scans']):
        assert len(scans)==2
        for row in scans:
            assert row['kfd']==[]and set(row['groups'])==groups
            assert all(value==[]for value in row['groups'].values())
            assert row.get('owned_pids',[])==[]
    assert strong['container_closure']['owned_containers_remaining']==[]
    assert external['owned_containers_remaining']==[]
    assert type(external['container_query_exit'])is int and external['container_query_exit']==0
    assert external['model_metadata_unchanged']is True
    tail=external['registry_tail']
    assert tail['label']==label and tail['event']=='window_release'
    assert tail['boot_id']==plan['boot_id']and tail['owner']=='synapse-lie-root'
    assert tail['future_grant']is False
    assert tail['receipt_sha256']==release_sha and tail['strong_closure_sha256']==strong_sha
    expected=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/label
    assert Path(tail['receipt'])==expected/'release.json'
    return dict(label=label,plan_sha256=plan_sha,strong_sha256=strong_sha,
        release_sha256=release_sha,registry_tail=tail,remote_root=str(expected),
        boot_id=plan['boot_id'],supervisor_pid=admission['supervisor_pid'],
        supervisor_start_ticks=admission['supervisor_start_ticks'],
        owned_identities=identities,original_operational_passed=strong['passed'],
        original_quality_verdict_unmodified=True,future_grant=False,
        live_process_absence_verified_by_this_CPU_function=False)


def bind_collected(directory, expected_label, expected_plan_sha):
    directory=Path(directory)
    verification=directory/'collection-verification.json'
    if not verification.is_file():
        raise NotReady('Original Mini has not completed verified local collection')
    raw=(directory/'window-plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected_plan_sha
    plan=json.loads(raw);assert plan['label']==expected_label
    root=directory/expected_label
    required=('strong-closure.json','release.json','external-check.json','external-check-exit.json','admission.json')
    if not all((root/n).is_file()for n in required):
        raise NotReady('Original Mini terminal receipt set is incomplete')
    read=lambda n:json.loads((root/n).read_bytes())
    code=read('external-check-exit.json')['actual_exit_code']
    assert type(code)is int and code==0
    result=validate_receipts(plan,expected_plan_sha,read('strong-closure.json'),sha(root/'strong-closure.json'),
        read('release.json'),sha(root/'release.json'),read('external-check.json'),read('admission.json'),
        json.loads(verification.read_bytes()))
    result['local_terminal_receipt_sha256']={n:sha(root/n)for n in required}
    result['collection_verification_sha256']=sha(verification)
    return result
