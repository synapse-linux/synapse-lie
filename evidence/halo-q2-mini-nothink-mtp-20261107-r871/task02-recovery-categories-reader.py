# SPDX-License-Identifier: MIT
"""Read-only fixed-category log projection; never export a line or payload."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import urllib.error
import urllib.request

root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r871')
raw=(root/'plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
p=json.loads(raw)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
harbor=Path(p['harbor_original_source_root'])/'agents/terminus_2/terminus_2.py'
assert hashlib.sha256(harbor.read_bytes()).hexdigest()==p['harbor_original_sources']['agents/terminus_2/terminus_2.py']
s=json.loads((root/'q2/session.json').read_bytes())
command=next(x for x in s['commands']if x['name']=='runner-02')
job=p['evaluation']['jobs'][1];assert job['task']=='fix-ocaml-gc'
base=root/'q2/benchmark/jobs'/job['job_name']
trials=[x for x in base.glob('*__*')if x.is_dir()];assert len(trials)==1
trial=trials[0]
# Closed categories only. No matched line, unknown token or command is emitted.
patterns={
    'native_context_recovery_entry':rb'Context length exceeded[.] Using fallback summarization[.]',
    'native_summary_full_attempt':rb'SUMMARIZATION: Attempting full summary',
    'native_summary_full_success':rb'SUMMARIZATION: Full summary succeeded',
    'native_summary_full_failure':rb'SUMMARIZATION: Full summary failed:',
    'native_summary_short_attempt':rb'SUMMARIZATION: Attempting short summary',
    'native_summary_short_success':rb'SUMMARIZATION: Short summary succeeded',
    'native_summary_short_failure':rb'SUMMARIZATION: Short summary failed:',
    'native_summary_ultimate_fallback':rb'SUMMARIZATION: Using ultimate fallback',
    'native_fallback_chat_failure':rb'Even fallback chat failed:',
    'native_unknown_LLM_error':rb'Unknown Error in LLM interaction:',
    'context_length_exceeded':rb'context_length_exceeded',
    'context_budget_exceeded':rb'context_budget_exceeded',
    'context_window_exception':rb'ContextWindowExceededError',
    'invalid_messages':rb'invalid_messages',
    'invalid_request':rb'invalid_request',
    'invalid_tool_output':rb'invalid_tool_output',
    'BadRequestError':rb'BadRequestError',
    'APIConnectionError':rb'APIConnectionError',
    'APITimeoutError':rb'APITimeoutError',
    'context_trim_attempt':rb'(?:[Tt]runcat|[Ss]ummariz|[Cc]ondens)[a-z]* (?:the )?(?:chat |message |conversation )?(?:history|context)',
    'HTTP_400':rb'(?:Error code:|HTTP/1\.[01]|HTTPStatusError:)[ ]*400',
}
rows=[]
for role,file in(('native_trial',trial/'trial.log'),('native_agent',trial/'agent/agent.log'),
                  ('original_runner',root/'q2/runner-02.log')):
    if not file.exists():
        rows.append(dict(role=role,present=False));continue
    assert file.is_file()and not file.is_symlink()and file.resolve().is_relative_to(root.resolve())
    assert file.stat().st_size<=8*1024**2
    bits=file.read_bytes();assert len(bits)<=8*1024**2
    rows.append(dict(role=role,present=True,bytes=len(bits),sha256=hashlib.sha256(bits).hexdigest(),
        mtime_ns=file.stat().st_mtime_ns,
        fixed_category_counts={name:len(re.findall(pattern,bits))for name,pattern in patterns.items()}))
server=s['server'];fields=Path('/proc',str(server['pid']),'stat').read_text().rsplit(') ',1)[1].split()
assert int(fields[19])==server['start_ticks']and fields[0]not in('Z','X')
metrics=[]
for name in('llm.requests.rejected','http.server.requests'):
    try:
        with urllib.request.urlopen(p['management_endpoint']+'/actuator/metrics/'+name,timeout=5)as response:
            bits=response.read(1024**2+1);assert len(bits)<=1024**2
            value=json.loads(bits)
        measurements=value.get('measurements',[])
        assert all(type(x.get('value'))in(int,float)for x in measurements)
        metrics.append(dict(name=name,http_status=200,measurements=measurements))
    except urllib.error.HTTPError as error:
        metrics.append(dict(name=name,http_status=error.code,available=False))
print(json.dumps(dict(schema='lie.task-request-error-category-projection.v1',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=job['task'],
    source_files=rows,public_numeric_metrics=metrics,
    runner_exit_recorded='actual_exit_code'in command,serialized_snapshot_only=True,
    categories_are_mentions_not_distinct_request_counts=True,
    root_cause_proven=False,raw_log_transferred=False,raw_text_transferred=False,
    read_only=True,new_GPU_work=False,new_model_request=False,restarted=False)))
