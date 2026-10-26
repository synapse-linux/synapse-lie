#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only post-release identity, owned-process, KFD and port checks."""
import hashlib
import json
from pathlib import Path
import time

base = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-indexer-query-reuse4-model256k-20261026-r421')
registry = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl')
import sys
expected_plan_sha256 = sys.argv[1]
assert len(expected_plan_sha256)==64
assert hashlib.sha256((base / 'plan.json').read_bytes()).hexdigest() == expected_plan_sha256
assert json.loads((base / 'plan.json').read_text())['label'] == base.name
strong = json.loads((base / 'strong-closure.json').read_text())
release_sha = hashlib.sha256((base / 'release.json').read_bytes()).hexdigest()
scans = []
for _ in range(2):
    kfd = sorted(p.name for p in Path('/sys/class/kfd/kfd/proc').iterdir())
    owned = []
    for row in strong['owned_identities']:
        stat = Path('/proc') / str(row['pid']) / 'stat'
        if stat.exists() and int(stat.read_text().rsplit(') ',1)[1].split()[19]) == row['start_ticks']:
            owned.append(row['pid'])
    groups = {}
    for row in strong['owned_identities']:
        members = []
        for proc in Path('/proc').iterdir():
            if not proc.name.isdecimal(): continue
            try:
                fields=(proc/'stat').read_text().rsplit(') ',1)[1].split()
                if fields[0]!='Z' and int(fields[2])==row['process_group']: members.append(int(proc.name))
            except (FileNotFoundError,PermissionError,ProcessLookupError): pass
        groups[str(row['process_group'])]=members
    scans.append({'kfd': kfd, 'owned_pids': owned, 'groups':groups})
    time.sleep(0.1)
plan_bytes=(base/'plan.json').read_bytes();plan=json.loads(plan_bytes)
plan_sha=hashlib.sha256(plan_bytes).hexdigest()
strong_sha=hashlib.sha256((base/'strong-closure.json').read_bytes()).hexdigest()
release=json.loads((base/'release.json').read_text())
receipts_match=(strong['plan_sha256']==release['plan_sha256']==plan_sha and
    strong['label']==base.name and release['strong_closure_sha256']==strong_sha and
    release['future_grant']is False and release['lease_policy']==plan['lease_policy'])
boot_matches=Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot_id']
import socket
ports={}
for port in plan['ports']:
 try:
  with socket.socket()as sock:sock.bind(('127.0.0.1',port))
  ports[str(port)]=True
 except OSError:ports[str(port)]=False
models_unchanged=True
for asset in plan['model_assets'].values():
    v=Path(asset['path']).stat()
    actual={'device':v.st_dev,'inode':v.st_ino,'bytes':v.st_size,'mtime_ns':v.st_mtime_ns,'ctime_ns':v.st_ctime_ns}
    models_unchanged = models_unchanged and actual==asset['stat']
tail = json.loads(registry.read_bytes().splitlines()[-1])
bpf_scans=[];program_ids=set();link_ids=set()
result = {'BPF_retirement_scans':bpf_scans,'owned_program_ids':sorted(program_ids),'owned_link_ids':sorted(link_ids),'scans': scans, 'release_sha256': release_sha,
          'registry_tail': tail, 'model_metadata_unchanged':models_unchanged, 'boot_matches':boot_matches, 'receipts_match':receipts_match,'ports_free':ports, 'passed':models_unchanged and boot_matches and receipts_match and all(ports.values()) and all(not s['kfd'] and not s['owned_pids'] and not any(s['groups'].values()) for s in scans)
          and tail['event'] == 'window_release' and tail['label'] == strong['label']
          and tail['receipt_sha256'] == release_sha and tail['strong_closure_sha256']==strong_sha and tail['receipt']==str(base/'release.json')}
result['passed'] = result['passed'] and all(not v for scan in bpf_scans for v in scan.values())
import importlib.util
spec=importlib.util.spec_from_file_location('storage_inspect',base/'storage-inspect.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
try:
    current=m.inspect(plan)
    saved_path=base/('0-'+plan['cases'][0]+'-storage.json')
    if saved_path.exists():saved=json.loads(saved_path.read_text())
    else:
        assert not strong['passed'], 'Successful workload lacks first storage record'
        saved=plan['expected_source_storage']
    result['automatic_backing_unchanged']=current==saved
    result['passed']=result['passed'] and current==saved
except Exception as exc:
    result['automatic_backing_error']=repr(exc);result['passed']=False
print(json.dumps(result, sort_keys=True))
raise SystemExit(0 if result['passed'] else 1)
