# SPDX-License-Identifier: MIT
"""Read only pinned public client code around context recovery, not task text."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
base = H / 'inspect-original-sampling.py'
qualified = json.loads((H / 'sampling-defaults-provenance.json').read_bytes())
expected = qualified['client_source_observer']['sha256']
assert hashlib.sha256(base.read_bytes()).hexdigest() == expected
source = base.read_text()
marker = '    rows.append(dict(source=name,source_sha256=digest,sampling_source_findings=findings))'
replacement = '''    public_lines=raw.decode().splitlines()
    wanted_lines=set()
    for line_no,line in enumerate(public_lines):
        lower=line.lower()
        if any(term in lower for term in ('context length exceeded','contextwindowexceeded','def _summarize')):
            wanted_lines.update(range(max(0,line_no-6),min(len(public_lines),line_no+17)))
    assert len(wanted_lines)<=200
    excerpts=[dict(line=i+1,public_source=public_lines[i])for i in sorted(wanted_lines)]
    rows.append(dict(source=name,source_sha256=digest,sampling_source_findings=findings,
                     public_context_recovery_source=excerpts))'''
assert source.count(marker) == 1
source = source.replace(marker, replacement)
assert source.count("'original-sampling-'") == 1
source = source.replace("'original-sampling-'", "'original-context-recovery-'")
exec(compile(source, str(base), 'exec'))
