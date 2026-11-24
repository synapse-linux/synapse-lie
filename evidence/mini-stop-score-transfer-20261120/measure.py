# SPDX-License-Identifier: MIT
"""CPU replay on retained logits. No requests, inference or benchmark edits."""
import array
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
validation = root / 'docs/development/validation'
prior = validation / 'mini-empty-reference-r1282-2026-11-20.json'
archive, = (here.parent / 'mini-nginx-sqlite-reference-20261120-r1282').glob('collected-*')
report = json.loads(prior.read_bytes())
sampler_path = here.parent / 'mini-headless-paired-stop-20261119-r1245/interpret.py'
sampler, breakers = runpy.run_path(str(sampler_path))['sampler']()
EOS = 248046


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rest_normalizer(row, competitor):
    # Offset-invariant log odds against the same complement of two token IDs.
    rest = [v for i, v in enumerate(row) if i != EOS and i != competitor]
    pivot = max(rest)
    return pivot + math.log(math.fsum(math.exp(v - pivot) for v in rest))


def distribution(row, history):
    settings = report['settings']
    options = sampler['opts'](settings['dry_multiplier'], settings['dry_base'],
                              settings['dry_allowed_length'], settings['dry_penalty_last_n'])
    adjusted, args = sampler['adjust'](sampler['f32'](row.tobytes()), None,
                                       sampler['u32'](history), options, breakers, len(row))
    ranked, n = sampler['distributions'](adjusted, args, len(row))
    return [dict(id=v.token, p=v.value) for v in ranked[:n]]


def exchange(base, donor, base_z, donor_z, competitor, history):
    out = {}
    for label, ids in [('stop_only', (EOS,)), ('competitor_only', (competitor,)),
                       ('both', (EOS, competitor))]:
        changed = array.array('f', base)
        for token in ids:
            changed[token] = base_z + (donor[token] - donor_z)
        ranked = distribution(changed, history)
        out[label] = next((v['p'] for v in ranked if v['id'] == EOS), 0.0)
    return out


def measure(cat, competitor):
    obs = report['observations'][cat]
    case = next(c for c in report['input_cases'] if c['category'] == cat)
    raw_case = (archive / case['file']).read_bytes()
    assert sha(raw_case) == case['sha256']
    data = json.loads(raw_case)
    history = (data['prompt_ids'] + data['prefix_ids'])[-64:]
    rows, norms = {}, {}
    for name, recorded in obs.items():
        path = (archive / (cat + '-lie.f32') if name == 'lie' else
                archive / 'capture' / (cat + '-' + name) / 'target-logits.f32')
        buf = path.read_bytes()
        assert sha(buf) == recorded['row_sha256']
        row = array.array('f', buf)
        assert len(row) == 248320 and all(map(math.isfinite, row))
        assert distribution(row, history) == recorded['retained']
        rows[name] = row
        norms[name] = rest_normalizer(row, competitor)
    native, nz = rows['lie'], norms['lie']
    result = {}
    for name in ('f32-a', 'f32-b', 'auto-a', 'auto-b'):
        ref, rz = rows[name], norms[name]
        shifts = [(native[t] - nz) - (ref[t] - rz) for t in (EOS, competitor)]
        assert math.isclose(shifts[0] - shifts[1], (native[EOS] - native[competitor]) -
                            (ref[EOS] - ref[competitor]), abs_tol=1e-12)
        result[name] = dict(reference_probability=obs[name]['end_turn_probability'],
                            lie_minus_reference_stop_log_odds=shifts[0],
                            lie_minus_reference_competitor_log_odds=shifts[1],
                            reference_into_lie=exchange(native, ref, nz, rz, competitor, history),
                            lie_into_reference=exchange(ref, native, rz, nz, competitor, history))
    return dict(competitor_id=competitor, lie_probability=obs['lie']['end_turn_probability'],
                comparisons=result)


if __name__ == '__main__':
    assert __debug__ and sys.byteorder == 'little' and array.array('f').itemsize == 4
    assert sha((archive / 'plan.json').read_bytes()) == report['plan_sha256']
    result = dict(source_plan_sha256=report['plan_sha256'], source_report_sha256=sha(prior.read_bytes()),
                  script_sha256=sha(Path(__file__).read_bytes()),
                  sampler_loader_sha256=sha(sampler_path.read_bytes()),
                  common_settings=report['settings'], original_distributions_reproduced=10,
                  denominator='raw logsumexp of all tokens except end of turn and the named continuation',
                  method='Transfer the donor score relative to its denominator into the recipient row. Keep every other score and the original sampler/history.',
                  sqlite=measure('sqlite', 5272), nginx=measure('nginx', 198),
                  new_task_attempts=0, new_model_forwards=0)
    print(json.dumps(result, allow_nan=False, indent=2))
