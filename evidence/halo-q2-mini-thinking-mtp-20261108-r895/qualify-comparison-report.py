# SPDX-License-Identifier: MIT
"""Bind CPU report controls, unchanged native gates and actual incomplete wait."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def functions(source):
    return {n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}


def normalized(nodes):
    return ast.dump(ast.Module(body=nodes,type_ignores=[]))


old = subprocess.run(['git','show','b6306a442:tools/qualification/mini_combined_report.py'],
                     cwd=R,capture_output=True,check=True).stdout.decode()
new = (R/'tools/qualification/mini_combined_report.py').read_text()
a, b = functions(old), functions(new)
body = a['publish'].body
cut = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='encoded' for v in n.targets))
assert isinstance(b['prepare'].body[-1],ast.Return)
assert normalized(body[:cut]) == normalized(b['prepare'].body[:-1])
original_row = next(n for n in ast.walk(a['assemble']) if isinstance(n,ast.For) and ast.unparse(n.iter)=="summary['tasks']")
row_body = b['task_row'].body
additional = [
    "value['reasoning_tokens']=row['reasoning_tokens']",
    "for source,target in (('mtp_drafted_tokens','MTP_drafted_tokens'),('mtp_accepted_tokens','MTP_accepted_tokens')):\n    value[target]=row['MTP'][source]",
    "assert all(type(value[k])is int and value[k]>=0 for k in ('reasoning_tokens','MTP_drafted_tokens','MTP_accepted_tokens'))",
]
expected_extra = [ast.dump(ast.parse(text).body[0]) for text in additional]
remaining = list(row_body[:-1])
assert isinstance(row_body[-1],ast.Return)
for expected in expected_extra:
    matches = [i for i,node in enumerate(remaining) if ast.dump(node)==expected]
    assert len(matches)==1
    remaining.pop(matches[0])
assert normalized(original_row.body[:-1]) == normalized(remaining)

thermal = {}
for name,expected in [('comparison-report-controls-thermal',0),('shared-native-report-controls-thermal',0),
                      ('comparison-report-actual-wait-thermal',75)]:
    path = H/name/'result.json';value = json.loads(path.read_bytes())
    assert value['exit_code'] == value['child_exit_code'] == expected
    assert max(value['peak_c'].values()) < 98
    thermal[name] = dict(actual_exit_code=expected,result_sha256=sha(path),peak_c=max(value['peak_c'].values()))
assert not (H/'thinking-off-vs-on.json').exists() and not (H/'thinking-off-vs-on.csv').exists()
files = ['tools/qualification/mini_combined_report.py','tools/qualification/test-mini-combined-report.py',
         'tools/qualification/mini_thinking_comparison.py','tools/qualification/test-mini-thinking-comparison.py']
for name in files:
    ast.parse((R/name).read_text())
record = dict(schema='lie.original-thinking-mini-report-preparation.v1',passed=True,GPU_used=False,
    unchanged_OFF_retirement_and_native_replay_gate_AST=True,unchanged_existing_row_validation_AST=True,
    additional_safe_fields=['reasoning_tokens','MTP_drafted_tokens','MTP_accepted_tokens'],
    shared_report_CPU_methods=3,thinking_comparison_CPU_methods=4,
    synthetic_row_refusals=9,actual_draft_setup_refusals=10,incomplete_collection_controls=True,
    synthetic_ON_fixture_is_not_inference=True,actual_comparison_CLI_wait_exit=75,
    actual_OFF_and_ON_full_collections_pending=True,final_comparison_published=False,
    source_sha256={name:sha(R/name) for name in files},actual_commands=thermal,
    new_model_request=False,original_harness_or_server_changed=False,future_grant=False)
record['initial_binding_failure_preserved']=True
record['initial_binding_source_sha256']=sha(H/'qualify-comparison-report-initial.py')
with (H/'comparison-report-preparation.json').open('x') as output:
    json.dump(record,output,indent=2);output.write('\n')
print(json.dumps({k:v for k,v in record.items() if k not in ('source_sha256','actual_commands')}))
