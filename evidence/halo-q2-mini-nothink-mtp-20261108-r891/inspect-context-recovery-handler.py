# SPDX-License-Identifier: MIT
"""Read the pinned public context-error handler, without running client code."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
base = H / 'inspect-context-recovery.py'
prior = json.loads((H / 'original-context-recovery-20261108T045538132788Z.json').read_bytes())
assert prior['actual_exit_code'] == 0
assert hashlib.sha256(base.read_bytes()).hexdigest() == prior['observer_source_sha256']
source = base.read_text()
marker = '    wanted_lines=set()\n'
extra = '''    for handler in ast.walk(tree):
        if isinstance(handler,ast.ExceptHandler) and isinstance(handler.type,ast.Name) and handler.type.id=='ContextLengthExceededError':
            wanted_lines.update(range(handler.lineno-1,handler.end_lineno))
'''
assert source.count(marker) == 1
source = source.replace(marker, marker + extra)
assert source.count("'original-context-recovery-'") == 1
source = source.replace("'original-context-recovery-'", "'original-context-recovery-handler-'")
exec(compile(source, str(base), 'exec'))
