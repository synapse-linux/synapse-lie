# SPDX-License-Identifier: MIT
"""Reuse the original-source observer to inspect public sampling forwarding."""
import hashlib
from pathlib import Path


H = Path(__file__).resolve().parent
base = H / 'inspect-original-sampling.py'
source = base.read_text()
old = "rows.append(dict(source=name,source_sha256=digest,sampling_source_findings=findings))"
new = r'''
    forwarding=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign):
            targets=' '.join(ast.unparse(target)for target in node.targets)
            if 'temperature' in targets:
                forwarding.append(dict(line=node.lineno,kind='assignment',target=targets,value=ast.unparse(node.value)))
        elif isinstance(node,ast.If)and 'temperature'in ast.unparse(node.test):
            forwarding.append(dict(line=node.lineno,kind='condition',expression=ast.unparse(node.test)))
    rows.append(dict(source=name,source_sha256=digest,sampling_source_findings=findings,
        public_source_forwarding=forwarding))
'''.lstrip('\n')
assert source.count(old) == 1
source = source.replace(old, new.lstrip())
old_prefix = "'original-sampling-'"
assert source.count(old_prefix) == 1
source = source.replace(old_prefix, "'original-sampling-forwarding-'")
exec(compile(source, str(base), 'exec'))
