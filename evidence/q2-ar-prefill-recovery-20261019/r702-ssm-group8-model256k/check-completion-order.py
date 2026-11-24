# SPDX-License-Identifier: MIT
"""Validate actual completion-script artifact dependencies before waiting."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
EXPECTED = {'collect.py', 'replay.py', 'analyze-result.py', 'context-orders.py',
            'per-call-attribution.py', 'publish-result.py', 'verify-result.py',
            're-attribute.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def literal_path(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
            return node.right.value
    return None


def artifacts(name):
    reads, writes = set(), set()
    for node in ast.walk(ast.parse((H / name).read_text())):
        if not isinstance(node, ast.Call):
            continue
        call = node.func
        if isinstance(call, ast.Name) and call.id == 'read' and node.args:
            path = literal_path(node.args[0])
            if path:
                reads.add(path)
        if isinstance(call, ast.Attribute):
            path = literal_path(call.value)
            if path and call.attr in ['read_text', 'read_bytes']:
                reads.add(path)
            if path and call.attr in ['write_text', 'write_bytes']:
                writes.add(path)
    return reads, writes


def stages(name):
    tree = ast.parse((H / name).read_text())
    assignments = [x for x in ast.walk(tree) if isinstance(x, ast.Assign) and
                   any(isinstance(t, ast.Name) and t.id == 'stages' for t in x.targets)]
    assert len(assignments) == 1
    return [row[0] for row in ast.literal_eval(assignments[0].value)]


def validate(order):
    assert len(order) == len(EXPECTED) and set(order) == EXPECTED
    outputs = {}
    for script in order:
        for path in artifacts(script)[1]:
            assert path not in outputs, ('Multiple artifact producers', path)
            outputs[path] = script
    edges = []
    for consumer in order:
        for path in sorted(artifacts(consumer)[0]):
            if path in outputs:
                producer = outputs[path]
                if producer != consumer:
                    assert order.index(producer) < order.index(consumer), (producer, path, consumer)
                    edges.append(dict(producer=producer, artifact=path, consumer=consumer))
    return edges


def main():
    original = stages('finish-after-driver.py')
    corrected = stages('finish-after-driver-r2.py')
    try:
        validate(original)
    except AssertionError as error:
        original_refusal = repr(error)
    else:
        raise AssertionError('Actual original circular order was accepted')
    edges = validate(corrected)
    assert dict(producer='verify-result.py', artifact='publication-verification.json',
                consumer='re-attribute.py') in edges
    rejected = []
    for earlier, later in [('verify-result.py', 'publish-result.py'),
                           ('publish-result.py', 'analyze-result.py'),
                           ('publish-result.py', 'per-call-attribution.py'),
                           ('re-attribute.py', 'verify-result.py')]:
        mutant = list(corrected)
        mutant.remove(earlier)
        mutant.insert(mutant.index(later), earlier)
        try:
            validate(mutant)
        except AssertionError:
            rejected.append(dict(earlier=earlier, later=later))
        else:
            raise AssertionError(('Invalid dependency order accepted', earlier, later))
    try:
        validate(corrected[:-1])
    except AssertionError:
        pass
    else:
        raise AssertionError('Missing final stage accepted')
    out = dict(passed=True, CPU_only=True, GPU_used=False, new_model_requests=0,
        original_order=original, original_order_rejected=original_refusal,
        corrected_order=corrected, actual_source_dependency_edges=edges,
        reordered_stage_mutants_rejected=rejected, missing_final_stage_rejected=True,
        sources_sha256={name: sha(H / name) for name in sorted(EXPECTED)},
        original_worker_sha256=sha(H / 'finish-after-driver.py'),
        corrected_worker_sha256=sha(H / 'finish-after-driver-r2.py'),
        checker_sha256=sha(Path(__file__)), actual_R702_qualification=False,
        no_model_restart=True, future_grant=False)
    (H / 'completion-order-checks.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, actual_original_order_rejected=True,
        actual_dependency_edges=len(edges), wrong_orders_rejected=len(rejected),
        new_GPU_work=False)))


if __name__ == '__main__':
    main()
