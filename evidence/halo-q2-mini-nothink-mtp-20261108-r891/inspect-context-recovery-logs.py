# SPDX-License-Identifier: MIT
"""Count native recovery messages derived from the hash-pinned public source."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
base = H / 'inspect-capacity-errors.py'
prior = json.loads((H / 'active-capacity-errors-20261108T045350619882Z.json').read_bytes())
assert prior['actual_exit_code'] == 0
assert hashlib.sha256(base.read_bytes()).hexdigest() == prior['observer_source_sha256']
source = base.read_text()
marker = "log_paths=[base/'q2/server.log',base/'q2/runner-01.log']"
extra = r'''import ast
name='agents/terminus_2/terminus_2.py'
public_path=Path(P['harbor_original_source_root'])/name
assert public_path.is_file() and not public_path.is_symlink() and public_path.stat().st_size<=4*1024**2
public_raw=public_path.read_bytes()
public_sha=hashlib.sha256(public_raw).hexdigest()
assert public_sha==P['harbor_original_sources'][name]
derived={}
for node in ast.walk(ast.parse(public_raw)):
    if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or not node.args:
        continue
    if node.func.attr not in ('debug','warning','info','error','exception'):
        continue
    arg=node.args[0]
    if isinstance(arg,ast.Constant) and isinstance(arg.value,str):
        text=arg.value
    elif isinstance(arg,ast.JoinedStr) and arg.values and isinstance(arg.values[0],ast.Constant):
        text=arg.values[0].value
    else:
        continue
    if isinstance(text,str) and 12<=len(text)<=256 and ('summarization:' in text.lower() or 'context length exceeded' in text.lower()):
        derived['public_Harbor_line_'+str(node.lineno)]=text.lower().encode()
assert 1<=len(derived)<=40
markers.update(derived)
out['capacity_errors']['public_Harbor_source_sha256']=public_sha
out['capacity_errors']['public_recovery_log_markers']={key:value.decode()for key,value in derived.items()}
'''
assert source.count(marker) == 1
source = source.replace(marker, extra + '\n' + marker)
assert source.count("'active-capacity-errors-'") == 1
source = source.replace("'active-capacity-errors-'", "'active-context-recovery-errors-'")
exec(compile(source, str(base), 'exec'))
