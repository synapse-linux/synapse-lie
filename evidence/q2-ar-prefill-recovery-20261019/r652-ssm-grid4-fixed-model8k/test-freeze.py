# SPDX-License-Identifier: MIT
"""Refuse stale predecessor, device ownership and unsafe fresh-state changes."""
import copy,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('freeze',H/'freeze-plan.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=m.local_ready();q,v=m.closed_predecessor(p)
tail=dict(event='window_release',boot_id=p['boot_id'],label=q['label'],receipt_sha256=v['release_sha256'],strong_closure_sha256=v['strong_sha256'],future_grant=False,receipt='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+q['label']+'/release.json')
live=dict(boot_id=p['boot_id'],kfd=[],tail=tail,release_sha256=v['release_sha256'],strong_sha256=v['strong_sha256'],model_stat=p['model_assets']['qwen']['stat'],storage=p['expected_source_storage'],memory_available_kib=p['min_memory_available_kib'],disk_free_bytes=p['min_disk_free_bytes'],CPU_mC=[60000],profiler_sha256=p['profiler_sha256'],installed_files={x['path']:x['sha256'] for x in p['installed_files']})
m.accept_live(p,q,v,live);refused=[]
for key in live:
    x=copy.deepcopy(live)
    x[key]=[] if key=='CPU_mC' else [123] if key=='kfd' else 0 if key in ['memory_available_kib','disk_free_bytes'] else None
    try:m.accept_live(p,q,v,x)
    except (AssertionError,TypeError,KeyError):refused.append(key)
    else:raise AssertionError('Accepted changed '+key)
for key in tail:
    x=copy.deepcopy(live);x['tail'][key]=None
    try:m.accept_live(p,q,v,x)
    except (AssertionError,TypeError,KeyError):refused.append('tail.'+key)
    else:raise AssertionError('Accepted changed tail '+key)
out=dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=refused,closed_predecessor_metadata_reverified=31,remote_array_archive_not_rehashed_here=True)
(H/'freeze-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
