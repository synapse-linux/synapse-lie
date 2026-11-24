# SPDX-License-Identifier: MIT
"""Inspect existing native verifier logs without exporting task or tool text."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
PIN='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw=(H/'window-plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==PIN
plan=json.loads(raw)
prior=H/'completed-native-verifier-failure-audit.json'
audit=json.loads(prior.read_text());assert audit['actual_exit_code']==0
selected=[r['task']for r in audit['observation']['native_reward_zero_no_exception_tasks']]
source=r'''import collections,datetime,hashlib,json,re
from pathlib import Path
P=FROZEN_PLAN;PIN=PLAN_PIN;SELECTED=SELECTED_TASKS
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda raw:hashlib.sha256(raw).hexdigest()
assert sha((base/'plan.json').read_bytes())==PIN
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
patterns={key:re.compile(value,re.I|re.M)for key,value in{
 'assertion':r'AssertionError|^E\s+assert\b',
 'no_space':r'No space left on device',
 'read_only_filesystem':r'Read-only file system',
 'permission_error':r'PermissionError|Permission denied',
 'missing_file':r'No such file or directory|FileNotFoundError',
 'module_import_error':r'ModuleNotFoundError|ImportError',
 'test_collection_error':r'ERROR collecting|errors? during collection|collection failed',
 'dependency_resolution_error':r'Failed to download|Failed to fetch|Could not resolve|Failed to install|No solution found|could not find a version',
 'command_not_found':r'command not found',
 'python_download_error':r'python-build-standalone|Failed to download.*python',
 'network_error':r'Network is unreachable|Could not resolve host|Temporary failure in name resolution|Connection refused|connection timed out',
 'TLS_error':r'certificate verify failed|SSL certificate problem|UnknownIssuer|invalid peer certificate',
 'timeout':r'TimeoutError|timed out',
 'syntax_error':r'SyntaxError',
 'no_tests_ran':r'no tests ran'}.items()}
allowed={'test-stdout.txt','test-stderr.txt','reward.txt','ctrf.json'}
rows=[]
for task in SELECTED:
 job=next(j for j in P['evaluation']['jobs']if j['task']==task)
 results=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/result.json'));assert len(results)==1
 receipt=results[0];native=json.loads(receipt.read_bytes())
 assert native['finished_at']and native['exception_info']is None and native['verifier_result']['rewards']=={'reward':0.0}
 directory=receipt.parent/'verifier';entries=[]
 if directory.is_dir():
  paths=list(directory.rglob('*'));assert len(paths)<=256
  for path in sorted(paths):
   if path.is_dir():continue
   relative=str(path.relative_to(directory));public=relative if relative in allowed else'OTHER_'+sha(relative.encode())
   item=dict(name=public,symlink=path.is_symlink(),bytes=path.lstat().st_size)
   if not path.is_symlink()and path.is_file()and path.stat().st_size<32*1024**2:
    raw=path.read_bytes();item['sha256']=sha(raw)
    if relative in('test-stdout.txt','test-stderr.txt'):
     text=raw.decode(errors='replace')
     item['closed_tag_occurrences']={key:len(rx.findall(text))for key,rx in patterns.items()}
     item['pytest_status_literals']=[dict(count=int(n),status=status)for n,status in re.findall(r'\b([0-9]+)\s+(passed|failed|skipped|errors?|warnings?)\b',text,re.I)]
     item['reported_HTTP_status_literals']=dict(collections.Counter(re.findall(r'HTTP status (?:client|server) error\s*\(([1-5][0-9]{2})\b',text,re.I)))
     item['public_dependency_host_occurrences']={host:text.count(host)for host in('astral.sh','github.com','pypi.org','files.pythonhosted.org')}
    if relative=='reward.txt':
     text=raw.decode().strip();assert text in('0','0.0');item['original_reward_literal']=float(text)
   entries.append(item)
 rows.append(dict(task=task,native_result_sha256=sha(receipt.read_bytes()),native_verifier_directory_exists=directory.is_dir(),
  native_verifier_result_keys=sorted(native['verifier_result']),files=entries))
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=PIN,tasks=rows,
 counts_are_literal_markers_not_distinct_causes=True,files_missing_from_expected_path_are_not_assumed_missing_everywhere=True,
 raw_private_text_exported=False,new_model_request=False,new_GPU_work=False,harness_or_runtime_modified=False,
 quality_verdicts_changed=False,future_grant=False)))
'''
for key,value in {'FROZEN_PLAN':plan,'PLAN_PIN':PIN,'SELECTED_TASKS':selected}.items():
    assert source.count(key)==1
    source=source.replace(key,repr(value))
ast.parse(source)
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=r.returncode,read_only=True,
 observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
 prior_verifier_audit_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),stderr=r.stderr.decode(errors='replace'))
if r.returncode==0:record['observation']=json.loads(r.stdout)
else:record['stdout']=r.stdout.decode(errors='replace')
with(H/'completed-verifier-execution-log-audit.json').open('x')as stream:json.dump(record,stream,indent=2);stream.write('\n')
print(json.dumps(dict(actual_exit_code=r.returncode,record=str(H/'completed-verifier-execution-log-audit.json'))))
raise SystemExit(r.returncode)
