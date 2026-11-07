#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only post-release check for the original Mini quality window."""
import hashlib
import json
from pathlib import Path
import time

base = Path(__file__).resolve().parent
registry = Path(json.loads((base/'plan.json').read_text())['registry_path'])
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
plan=json.loads((base/'plan.json').read_text())
models_unchanged=True
for asset in plan['model_assets'].values():
    v=Path(asset['path']).stat()
    actual={'device':v.st_dev,'inode':v.st_ino,'bytes':v.st_size,'mtime_ns':v.st_mtime_ns,'ctime_ns':v.st_ctime_ns}
    models_unchanged = models_unchanged and actual==asset['stat']
tail = json.loads(registry.read_bytes().splitlines()[-1])
result = {'scans': scans, 'release_sha256': release_sha,
          'registry_tail': tail, 'model_metadata_unchanged':models_unchanged, 'passed':models_unchanged and all(not s['kfd'] and not s['owned_pids'] and not any(s['groups'].values()) for s in scans)
          and tail['event'] == 'window_release' and tail['label'] == strong['label']
          and tail['receipt_sha256'] == release_sha}
import socket,subprocess
ports={}
for port in plan['ports']:
    try:
        with socket.socket() as sock:sock.bind(('127.0.0.1',port))
        ports[str(port)]=True
    except OSError:ports[str(port)]=False
container=subprocess.run(['docker','ps','-a','--format','{{.ID}}\t{{.Label "com.docker.compose.project"}}'],capture_output=True,text=True,timeout=30)
projects=set(strong.get('container_closure',{}).get('owned_projects',[]))
remaining=[row for row in container.stdout.splitlines() if '\t' in row and row.split('\t',1)[1].casefold() in projects]
result.update(ports_free=ports,owned_containers_remaining=remaining,container_query_exit=container.returncode)
result['passed']=result['passed'] and all(ports.values()) and container.returncode==0 and not remaining and 'container_closure' in strong
print(json.dumps(result, sort_keys=True))
raise SystemExit(0 if result['passed'] else 1)
