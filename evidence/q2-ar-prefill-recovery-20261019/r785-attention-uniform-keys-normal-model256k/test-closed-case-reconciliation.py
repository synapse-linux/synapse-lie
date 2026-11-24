# SPDX-License-Identifier: MIT
"""Replay the actual closed R780 witnesses and reject last-frontier bookkeeping faults."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

H = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
spec = importlib.util.spec_from_file_location('closed_case_reader', H / 'reconcile-closed-cases.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
prior = H.parent / 'r780-attention-uniform-keys-model256k'
old = read(prior / 'window-plan.json')
root = prior / old['label']
assert read(prior / 'verification.json')['passed']
assert read(prior / 'publication-verification.json')['passed']
p = read(H / 'window-plan.json')
for indices in ((2,), (2, 3), (4, 5)):
    proof = m.case_proof(root, p, indices)
    assert proof['passed'] and proof['full_output_streams'] == len(indices) * 128
refused = []
with tempfile.TemporaryDirectory(prefix='closed-case-faults-') as tmp:
    target = Path(tmp)
    names = ['reference-frontiers.json', 'strong-closure.json']
    names += [str(i) + '-' + p['case_specs'][i]['name'] + suffix
        for i in (4, 5) for suffix in ('-case-review.json', '-exit.json')]
    for name in names:
        (target / name).write_bytes((root / name).read_bytes())
    case_path = target / '5-candidate-a-case-review.json'
    original = read(case_path)
    strong = read(target / 'strong-closure.json')
    faults = [
        ('last-output', lambda c: c['points'][-1]['native_output_ids'].__setitem__(-1, -1)),
        ('short-last-output', lambda c: c['points'][-1]['native_output_ids'].pop()),
        ('missing-last-frontier', lambda c: c['points'].pop()),
        ('wrong-last-context', lambda c: c['points'][-1].__setitem__('context', 2048)),
        ('zero-last-PP', lambda c: c['points'][-1].__setitem__('prefill_ns', 0)),
        ('float-last-TG', lambda c: c['points'][-1].__setitem__('decode_ns', 1.0)),
        ('different-prefix', lambda c: c['points'][-1].__setitem__('physical_input_sha256', '0' * 64)),
        ('wrong-arm', lambda c: c.__setitem__('candidate', False)),
        ('wrong-role', lambda c: c.__setitem__('predeclared_process_warmup', True))]
    for name, change in faults:
        case = copy.deepcopy(original)
        change(case)
        case_path.write_text(json.dumps(case))
        changed = copy.deepcopy(strong)
        # Rehash deliberately, so semantic checks must catch the altered data.
        changed['artifact_hashes'][case_path.name] = sha(case_path)
        (target / 'strong-closure.json').write_text(json.dumps(changed))
        try:
            m.case_proof(target, p, (4, 5))
        except AssertionError:
            refused.append(name)
        else:
            raise AssertionError('Malformed closed witness accepted: ' + name)
    case_path.write_bytes((root / case_path.name).read_bytes())
    (target / 'strong-closure.json').write_bytes((root / 'strong-closure.json').read_bytes())
    assert m.case_proof(target, p, (4, 5))['passed']
out = dict(passed=True, CPU_only=True, GPU_used=False, current_model_outputs_read=False,
    historical_reference='R780', complete_closed_groups_replayed=3,
    last_frontier_and_role_defects_refused=refused,
    tested_source_sha256=sha(H / 'reconcile-closed-cases.py'),
    historical_reference_strong_sha256=sha(root / 'strong-closure.json'),
    actual_new_model_qualification=False)
(H / 'closed-case-reader-preparation.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
