# SPDX-License-Identifier: MIT
"""Check final-verifier preparation using closed R720 and an empty CPU replica."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
prior = H.parent / 'r720-attention-tagged-normal-model256k'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
original, candidate = prior / 'verify-normal.py', H / 'verify-result.py'
assert read(prior / 'finish-closed-start.json')['source_sha256']['verify-normal.py'] == sha(original)
closed = read(prior / 'publication-verification.json')
assert closed['passed'] and closed['integer_ns_rates_and_orders_independently_verified']
assert closed['result_sha256'] == sha(prior / 'result.json')


def arithmetic_nodes(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    selected = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('equal', 'rate'):
            selected[node.name] = ast.dump(node, include_attributes=False)
        if isinstance(node, ast.For):
            names = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            if names == {'phase', 'key', 'tokens'}:
                selected['aggregate_per_context_and_whole_order_rates'] = ast.dump(node, include_attributes=False)
            if names == {'actual'}:
                selected['every_context_order_and_sign'] = ast.dump(node, include_attributes=False)
    assert len(selected) == 4, selected.keys()
    return selected


assert arithmetic_nodes(original) == arithmetic_nodes(candidate)
plan = read(H / 'window-plan.json')
assert plan['same_binary'] and not plan['candidate_is_normal_default'] and not plan['normal_default_changed']
assert plan['variant_environment_variable'] == 'LIE_DIAG_ATTENTION_UNIFORM_KEYS'
assert plan['depths'] == list(range(2048, 262145, 2048))
compile(candidate.read_bytes(), str(candidate), 'exec')
with tempfile.TemporaryDirectory(prefix='lie-final-verifier-guard-') as directory:
    root = Path(directory)
    case = root / 'evidence/campaign/case'
    case.mkdir(parents=True)
    shutil.copyfile(candidate, case / candidate.name)
    shutil.copyfile(H / 'window-plan.json', case / 'window-plan.json')
    before = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    child = subprocess.run([sys.executable, '-B', str(case / candidate.name)],
        capture_output=True, text=True, timeout=10)
    assert child.returncode == 1 and 'result.json' in child.stderr
    assert before == {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
out = dict(passed=True, CPU_only=True, GPU_used=False, current_model_outputs_read=False,
    unchanged_independent_integer_arithmetic=True, identical_AST_sections=4,
    qualified_reference_source_sha256=sha(original),
    qualified_reference_publication_sha256=sha(prior / 'publication-verification.json'),
    tested_source_sha256=sha(candidate), checker_sha256=sha(Path(__file__)),
    frozen_plan_sha256=sha(H / 'window-plan.json'), premature_verification_refused=True,
    actual_empty_replica_exit_code=child.returncode, no_partial_publication=True,
    full_current_model_qualification=False, new_GPU_work=False)
(H / 'final-verifier-preparation.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
