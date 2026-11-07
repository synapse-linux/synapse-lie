# SPDX-License-Identifier: MIT
import datetime,hashlib,json,re
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r867');raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id'];job=p['evaluation']['jobs'][7];assert job['task']=='regex-log'
s=json.loads((root/'q2/session.json').read_bytes());command=next(x for x in s['commands']if x['name']=='runner-08');assert 'actual_exit_code'in command
trials=[x for x in(root/'q2/benchmark/jobs'/job['job_name']).glob('*__*')if x.is_dir()];assert len(trials)==1;trial=trials[0];raw=(trial/'result.json').read_bytes();v=json.loads(raw);assert v.get('finished_at')and v['task_name']in(job['task'],'terminal-bench/'+job['task']);assert v.get('exception_info')is None
reward=(v.get('verifier_result')or{}).get('rewards')or{};assert reward.get('reward')==0
assert re.findall('(?:FAILED|ERROR)\\s+(?:\\S*/)?(test_[A-Za-z0-9_]+\\.py)::(test_[A-Za-z0-9_]+)', 'FAILED tests/test_outputs.py::test_regex')==[('test_outputs.py','test_regex')]
files={}
for name in ['test-stdout.txt','test-stderr.txt','reward.txt','reward.json']:
 f=trial/'verifier'/name
 if not f.exists():continue
 assert f.is_file()and not f.is_symlink()and f.stat().st_size<=2*1024**2;bits=f.read_bytes();text=bits.decode(errors='replace');lower=text.casefold()
 markers=['assertionerror','filenotfounderror','syntaxerror','permissionerror','no tests ran','collection error','jsondecodeerror','command not found']
 nodes=re.findall('(?:FAILED|ERROR)\\s+(?:\\S*/)?(test_[A-Za-z0-9_]+\\.py)::(test_[A-Za-z0-9_]+)',text)
 summaries={}
 for count,kind in re.findall(r'([0-9]+)\s+(failed|passed|skipped|errors?|warnings?|xfailed|xpassed)\b',lower):summaries[kind]=int(count)
 if name=='test-stdout.txt':assert hashlib.sha256(bits).hexdigest()=='fa8ad56c2ac1e3e851afdf2fdb5eb7505b10f18bdb2269688ed9a778c8bcd349'
 files[name]=dict(bytes=len(bits),sha256=hashlib.sha256(bits).hexdigest(),marker_mentions={k:lower.count(k)for k in markers},public_pytest_node_names=sorted(set('::'.join(x)for x in nodes)),last_summary_count_mentions=summaries)
assert files
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest(),task=job['task'],reward=0,exception_type=None,actual_runner_exit_code=command['actual_exit_code'],original_receipt_sha256=hashlib.sha256(raw).hexdigest(),verifier_files=files,read_only=True,new_model_request=False,raw_log_transferred=False,raw_response_transferred=False,raw_command_transferred=False)))
