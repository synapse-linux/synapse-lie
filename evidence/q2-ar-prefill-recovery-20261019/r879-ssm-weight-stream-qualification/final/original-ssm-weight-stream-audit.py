# SPDX-License-Identifier: MIT
"""Reuse the full WGP sentinel/ABI/descriptor intake for the weight-cache axis."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import re

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ssm_stream_audit_coordinates', Q / 'ssm-weight-stream-qualification-compose.py')
coordinate_owner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coordinate_owner)


def cache_policy_check(objects, output):
    """Inspect only instruction rows already byte-checked over full ELF extents."""
    output = Path(output)
    rows = {}
    allowed = {'buffer_load_u16', 'buffer_load_b128'}
    for arm in ('native', 'candidate'):
        measured = objects[arm]['projection']['ISA']
        if measured['full_function_byte_coverage'] is not True:
            raise ValueError('Unverified complete SSM instruction coverage')
        counts = {name: count for name, count in measured['instructions'].items()
                  if name.startswith('buffer_load_')}
        if set(counts) != allowed or any(type(v) is not int or v <= 0 for v in counts.values()):
            raise ValueError('Unknown or missing complete SSM weight-load widths')
        text = (output / (arm + '-projection-ISA.txt')).read_text()
        loads = [line.split('//', 1)[0].strip() for line in text.splitlines()
                 if re.match(r'^\s+buffer_load_', line)]
        actual = {name: sum(line.split()[0] == name for line in loads) for name in allowed}
        if counts != actual or len(loads) != sum(actual.values()):
            raise ValueError('Weight-policy rows do not cover every encoded buffer load')
        for line in loads:
            if bool(re.search(r'\bslc\b', line)) != (arm == 'candidate') or re.search(r'\b(?:glc|dlc)\b', line):
                raise ValueError('Unexpected complete SSM cache-policy bits')
        if len(re.findall(r'\bslc\b', text)) != (len(loads) if arm == 'candidate' else 0):
            raise ValueError('Cache flag outside the qualified weight-load surface')
        rows[arm] = dict(load_instructions=counts, flagged_instructions=len(loads) if arm == 'candidate' else 0)
    if rows['native']['load_instructions'] != rows['candidate']['load_instructions']:
        raise ValueError('Cache policy changed the weight-load instruction counts')
    # No change to the separate boundary is part of this hypothesis.
    if objects['native']['boundary']['ISA']['code_sha256'] != objects['candidate']['boundary']['ISA']['code_sha256']:
        raise ValueError('Original SSM boundary function bytes changed')
    return dict(aux={'native': 0, 'candidate': 2}, rows=rows,
                boundary_function_bytes_identical=True,
                physical_cache_traffic_or_performance_measured=False)


def audit_source(raw):
    changed = raw.decode()
    edits = (
        ('DenseF16SsmEpilogueVectorKernelI', 'DenseF16SsmWeightStreamKernelI'),
        ('SsmEpilogueVectorBoundaryKernel', 'SsmWeightStreamBoundaryKernel'),
        ('    out=dict(passed=True,GPU_used=False,model_inference=False,',
         "    policy=cache_policy_check({arm:results[arm]['kernels'] for arm in ('native','candidate')},a.output)\n"
         '    out=dict(cache_policy=policy,passed=True,GPU_used=False,model_inference=False,'),
    )
    before = changed
    for old, new in edits:
        if changed.count(old) != 1 or new in changed:
            raise ValueError('Complete SSM auditor anchor changed: ' + old)
        changed = changed.replace(old, new, 1)
    reverse = changed
    for old, new in reversed(edits):
        reverse = reverse.replace(new, old, 1)
    if reverse != before:
        raise ValueError('Complete SSM audit edits are not reversible')
    old_ast = {n.name: ast.dump(n) for n in ast.parse(before).body if isinstance(n, ast.FunctionDef)}
    new_ast = {n.name: ast.dump(n) for n in ast.parse(changed).body if isinstance(n, ast.FunctionDef)}
    for name in ('validate_metadata', 'descriptor_controls'):
        if old_ast[name] != new_ast[name]:
            raise ValueError('Original complete-module metadata/selection reader changed')
    return changed.encode()


ORIGINAL_AUDITOR = (Q / 'ssm-epilogue-vector-audit.py').read_bytes()
ORIGINAL_AUDITOR_SHA256 = hashlib.sha256(ORIGINAL_AUDITOR).hexdigest()
# Reuse the byte-checked ELF, complete-function, ABI and resource checker.
# The source transformation changes expected identities/mode, never evidence.
exec(compile(audit_source(ORIGINAL_AUDITOR), str(Q / 'ssm-epilogue-vector-audit.py'), 'exec'), globals())
