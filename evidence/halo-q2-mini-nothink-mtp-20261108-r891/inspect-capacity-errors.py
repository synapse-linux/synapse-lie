# SPDX-License-Identifier: MIT
"""Read bounded owned-log tails; export closed error categories, never content."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
base = H / 'inspect-active-task.py'
qualified = json.loads((H / 'live-audit-qualification.json').read_bytes())
expected = next(row['sha256'] for row in qualified['source_pins']
                if row['path'] == str(base.relative_to(R)))
assert hashlib.sha256(base.read_bytes()).hexdigest() == expected
source = base.read_text()
marker = "out['task_verdict_inferred'] = False"
extra = r'''
out['capacity_errors'] = dict(prompt_budget_field_present='prompt_budget' in after,
    prompt_budget=None, logs=[], raw_log_content_exported=False,
    marker_counts_are_not_distinct_failures=True)
budget=after.get('prompt_budget')
if isinstance(budget,dict):
    out['capacity_errors']['prompt_budget']={key:value for key,value in budget.items()
        if type(value) in (int,float,bool,type(None))}
markers={
    'core_context_budget':b'context_budget_exceeded',
    'wire_context_length':b'context_length_exceeded',
    'wire_context_length_message':b'context length exceeded',
    'client_context_exception':b'contextwindowexceedederror',
    'client_bad_request_exception':b'badrequesterror',
    'client_internal_server_exception':b'internalservererror',
    'HTTP_400':b'400 bad request',
    'HTTP_500':b'500 internal server error',
    'parse_JSON_marker':b'failed to parse json',
    'agent_timeout_marker':b'agenttimeouterror'}
log_paths=[base/'q2/server.log',base/'q2/runner-01.log']
log_paths+=sorted(root.glob('*__*/trial.log'))
log_paths+=sorted(root.glob('*__*/agent/*.log'))
assert len(log_paths)<=32
for path in log_paths:
    if not path.exists():
        out['capacity_errors']['logs'].append(dict(path=str(path.relative_to(base)),present=False))
        continue
    assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(base.resolve())
    with path.open('rb') as stream:
        size=stream.seek(0,2);start=max(0,size-2*1024**2);stream.seek(start);raw=stream.read(2*1024**2+1)
    assert len(raw)<=2*1024**2
    lines=raw.lower().splitlines()
    out['capacity_errors']['logs'].append(dict(path=str(path.relative_to(base)),present=True,
        bytes_at_read=size,tail_start_offset=start,tail_bytes=len(raw),
        tail_sha256=hashlib.sha256(raw).hexdigest(),
        marker_line_counts={key:sum(value in line for line in lines) for key,value in markers.items()},
        unclassified_tail_lines=sum(not any(value in line for value in markers.values()) for line in lines)))
'''
assert source.count(marker) == 1
source = source.replace(marker, marker + '\n' + extra)
assert source.count("'active-task-audit-'") == 1
source = source.replace("'active-task-audit-'", "'active-capacity-errors-'")
exec(compile(source, str(base), 'exec'))
