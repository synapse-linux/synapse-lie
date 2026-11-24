# SPDX-License-Identifier: MIT
"""Adapt only normal-artifact identities; retain qualified rate and decision arithmetic."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
O = H.parent / 'r780-attention-uniform-keys-model256k'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
names = ['analyze-result.py', 'per-call-attribution.py', 'check-postprocessing.py',
    'publish-result.py', 'check-publication-guards.py', 'verify-result.py',
    'check-final-verifier.py', 'test-publication-preparation.py']
records = []
for name in names:
    target = H / name
    assert not target.exists(), target
    s = (O / name).read_text()
    for before, after in [('ATTENTION-UNIFORM-KEYS-MODEL256K-R780', 'ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785'),
        ('qwen-attention-uniform-keys-model256k-r780', 'qwen-attention-uniform-keys-normal-model256k-r785'),
        ('synapse-lie.attention-uniform-keys-model256k.v1', 'synapse-lie.attention-uniform-keys-normal-model256k.v1'),
        ('R780', 'R785'), ('r780', 'r785')]:
        s = s.replace(before, after)
    s = s.replace("plan['same_binary'] and plan['same_executable_path']", "not plan['same_binary'] and not plan['same_executable_path']")
    s = s.replace("plan['candidate_is_normal_default'] is False and plan['variant_environment_variable']=='LIE_DIAG_ATTENTION_UNIFORM_KEYS'",
                  "plan['candidate_is_normal_default'] is True and plan['variant_environment_variable'] is None")
    s = s.replace("plan['same_binary'] and not plan['candidate_is_normal_default']", "not plan['same_binary'] and plan['candidate_is_normal_default']")
    s = s.replace("plan['variant_environment_variable'] == 'LIE_DIAG_ATTENTION_UNIFORM_KEYS'", "plan['variant_environment_variable'] is None")
    s = s.replace("p['candidate_is_normal_default'] is False and p['same_binary'] is True", "p['candidate_is_normal_default'] is True and p['same_binary'] is False")
    s = s.replace("p['variant_environment_variable'] == 'LIE_DIAG_ATTENTION_UNIFORM_KEYS'", "p['variant_environment_variable'] is None")
    s = s.replace("result['diagnostic_environment'] == 'LIE_DIAG_ATTENTION_UNIFORM_KEYS'", "result['diagnostic_environment'] is None")
    s = s.replace("result['same_binary_OFF_ON'] is True", "result['same_binary_OFF_ON'] is False")
    s = s.replace('same_binary_OFF_ON=True', 'same_binary_OFF_ON=False')
    s = s.replace("diagnostic_environment='LIE_DIAG_ATTENTION_UNIFORM_KEYS'", 'diagnostic_environment=None, candidate_is_normal_default=True')
    s = s.replace('actual_private_launches_OFF_ON', 'actual_uniform_launches_by_arm')
    s = s.replace("command['same_binary'] is True", "command['same_binary'] is False")
    s = s.replace("assert command['env_delta']['LIE_DIAG_ATTENTION_UNIFORM_KEYS'] == ('1' if spec['candidate'] else '0')",
                  "assert 'LIE_DIAG_ATTENTION_UNIFORM_KEYS' not in command['env_delta']")
    s = s.replace("if name == 'qwen-bench' else", "if name in ('qwen-control', 'qwen-candidate') else")
    s = s.replace('private_shared_core_model_functional_gate_passed', 'automatic_normal_shared_core_model_functional_gate_passed')
    if name == 'check-publication-guards.py':
        s = s.replace("'collect.py':'keeper", "'collect-normal.py':'keeper").replace("'replay.py':'verification", "'replay-normal.py':'verification")
    if name == 'verify-result.py':
        s = s.replace("['source_sha256', 'current_source_sha256', 'binary_source_sha256_at_build', 'analysis_source_sha256']",
                      "['source_sha256', 'current_source_sha256', 'analysis_source_sha256']")
        marker = 'samples = list(csv.DictReader'
        extra = """normal_source = read(E / 'r758-q8-cu-normal-model256k/window-plan.json')
assert p['binary_source_sha256_at_build']['control'] == normal_source['current_source_sha256']
assert p['binary_source_sha256_at_build']['candidate'] == p['source_sha256']
build_root = E / 'r784-attention-uniform-keys-normal-build-r3'
build_plan = read(build_root / 'masked-build-plan.json')
build_root = build_root / build_plan['label']
build_receipt = read(build_root / 'workspace/build-receipt.json')
assert sha(build_root / 'workspace/build-receipt.json') == p['build_receipt_sha256']
assert build_receipt['binaries']['captured']['sha256'] == p['candidate_binary_sha256']
for pin in [*build_receipt['archives'].values(), *build_receipt['binaries'].values()]:
    assert sha(build_root / 'workspace' / pin['path']) == pin['sha256']
"""
        assert marker in s
        s = s.replace(marker, extra + marker, 1)
    if name == 'publish-result.py':
        s = s.replace('Same R779 executable/path/fatbin;only LIE_DIAG_ATTENTION_UNIFORM_KEYS OFF/ON.',
            'Saved normal R757 and R784 executables;automatic shared C17 selection,no private attention environment selector.')
        s = s.replace('Native/private complete loaded images pass;', 'Each arm own exact normal attention image passes both capture roles;')
        s = s.replace('Retain this small positive for automatic normal-source delivery qualification;',
            'Retain this small positive for final automatic-normal artifact admission;')
        s = s.replace('Prepare automatic shared-core delivery over the qualified native early/late envelope, preserve native AR/MTP/tails and wide-mask fallback, then verify the actual default artifact and launch.',
            'Finalize normal-artifact admission from this complete model evidence and the R784 build gate; preserve native AR/MTP/tails and wide-mask fallback.')
        s = s.replace('normal-source delivery qualification', 'normal-artifact admission')
    ast.parse(s, filename=str(target))
    target.write_text(s)
    records.append(dict(source=str((O / name).relative_to(R)), source_sha256=sha(O / name),
        candidate=str(target.relative_to(R)), candidate_sha256=sha(target)))


def math_nodes(path):
    out = {}
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name in ('equal', 'rate'):
            out[node.name] = ast.dump(node, include_attributes=False)
        if isinstance(node, ast.For):
            names = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            if names in ({'phase', 'key', 'tokens'}, {'actual'}):
                out['rates' if 'phase' in names else 'orders'] = ast.dump(node, include_attributes=False)
    return out


assert len(math_nodes(O / 'verify-result.py')) == 4
assert math_nodes(O / 'verify-result.py') == math_nodes(H / 'verify-result.py')
(H / 'publication-source-composition.json').write_text(json.dumps(dict(passed=True,
    CPU_only=True, GPU_used=False, active_model_samples_read=False,
    independent_integer_arithmetic_AST_sections_preserved=4, records=records,
    normal_binary_binding_only=True, numerical_and_workload_source_changed=False), indent=2) + '\n')
print(json.dumps(dict(passed=True, programs=len(records), active_model_samples_read=False)))
