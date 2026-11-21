# SPDX-License-Identifier: MIT
"""Audit the restore and observer controls on the original SQLite prompt tail."""
import json
import math
import re
import runpy

from audit_mini_sqlite_frontiers import EV, SOURCES, check_window, read, require, sha
from decoder_residual_updates import decompose, dot, subtract, unexplained_by_scalar_mixing
from gdn_boundary_review import read_f32

COLD_SCOPE = 'mini-sqlite-cold-prefill-20261121-r1308'
COLD_PLAN = '0d5c25eb94227497daaace6667ce5c001cbb7538ac717491dbbf3d043325b6b3'


def distribution(row_path, turn, sampler, breakers):
    controls = sampler['opts'](allowed=11, mult=5.359375)
    logits, args = sampler['adjust'](sampler['f32'](row_path.read_bytes()), None,
                                     sampler['u32'](turn['prompt_ids'][-64:]), controls, breakers, 248320)
    ranked, count = sampler['distributions'](logits, args, 248320)
    probs = {entry.token: entry.value for entry in ranked[:count]}
    require(math.isclose(math.fsum(probs.values()), 1., abs_tol=1e-12, rel_tol=0), 'probability mass')
    return {'recorded_first_token_probability': probs.get(turn['prefix_ids'][0], 0),
            'eot_probability': probs.get(248046, 0), 'eligible_tokens': count}


def layer_distances(native, reference):
    """Last physical token only. Increment projections include propagated input error."""
    n = read(native/'capture.json')['artifacts']
    r = read(reference/'result.json')['activation_trace']['artifacts']

    def pair(layer, stage):
        name = f'activation-{layer:02}-{stage}.f32'
        size = 10240 if stage=='ffn' else 2560
        return (read_f32(native/name, size, n[name]['sha256']), read_f32(reference/name, size, r[name]['sha256']))

    final = subtract(*pair(47, 'ffn'))
    final_energy = dot(final, final)
    layers = []
    prev_pair = None
    previous = None
    for index in range(48):
        values = {'layer': index}
        for stage in ('attention', 'ffn'):
            lhs, rhs = pair(index, stage)
            error = subtract(lhs, rhs)
            energy = dot(error, error)
            scale = dot(rhs, rhs)
            values[stage+'_rms'] = math.sqrt(energy/len(error))
            values[stage+'_relative_l2'] = math.sqrt(energy/scale) if scale else None
            if stage=='attention':
                attention = (lhs,rhs)
            else:
                residual = (lhs,rhs)
                if index >= 2:
                    diag = decompose(prev_pair, residual, attention, final, 2560)
                    values['outside_attention_span_squared_fraction'] = diag['orthogonal_squared_fraction']
                    values['single_engine_rank_one_relative_residual'] = diag['single_engine_rank_one_relative_residual']
                    values['outside_scalar_mix_squared_fraction'] = unexplained_by_scalar_mixing(prev_pair, residual, attention, 2560)
                prev_pair = residual
                # Block 0 has no recorded input row. Its entry includes any input difference.
                increment = error if previous is None else subtract(error, previous)
                values['signed_share_of_final_residual_error'] = dot(increment, final)/final_energy if final_energy else None
                previous = error
        layers.append(values)
    if final_energy:
        require(math.isclose(math.fsum(x['signed_share_of_final_residual_error'] for x in layers), 1., abs_tol=1e-12),
                'layer increments must recover the measured terminal residual')
    return layers


def main():
    old, old_plan, _, old_receipt = check_window(*SOURCES[0][:3])
    new, plan, _, receipt = check_window(COLD_SCOPE, COLD_PLAN, True)
    prior = read(old/'prefill.case.json')
    cold = read(new/'cold.case.json')
    layers = read(new/'layers.case.json')
    require(prior.pop('restore_prompt_tokens')==2048 and prior==cold==dict(layers, independent_prefix_oracle=True),
            'same physical case and controls')
    require(plan['lie_client_sha256']==old_plan['lie_client_sha256'] and plan['external_runtime']==old_plan['external_runtime']
            and plan['generation_controls']==old_plan['generation_controls'] and plan['model_assets']==old_plan['model_assets'],
            'common executable, runtime, sampling and model')
    turn_file, = (EV/SOURCES[-1][0]).glob('collected-*/terminal.case.json')
    require(sha(turn_file)=='ace2d2c5e9df52cafc6ba0b9739ee4a12f0b5b187c0975a47df300115d3aac5a','original history')
    turn=read(turn_file)
    require(turn['prompt_ids']==cold['prompt_ids'], 'physical IDs')
    sampler_file = EV/'mini-headless-paired-stop-20261119-r1245/interpret.py'
    require(sha(sampler_file)=='d0be535bb5a6e55816c976b93fd358469eda1afd5b3246ae1f3968e4db32857e','sampler identity')
    sampler, breakers = runpy.run_path(str(sampler_file))['sampler']()
    native = new/'capture/lie-cold'
    restored = old/'capture/lie-prefill'
    native_trace = new/'capture/lie-layers'
    ref_plain = new/'capture/reference-cold'
    ref_trace = old/'capture/reference-prefill'
    review = read(new/'independent-review.json')
    state = {}
    for name, item in read(restored/'capture.json')['artifacts'].items():
        count = item['bytes']//4
        lhs = read_f32(native/name, count, read(native/'capture.json')['artifacts'][name]['sha256'])
        rhs = read_f32(restored/name, count, item['sha256'])
        equal = lhs.tobytes()==rhs.tobytes()
        require(equal==review['matched_cold_restore'][name], 'restore replay')
        state[name]={'floats':count, 'bit_identical':equal, 'sha256_cold':sha(native/name),
                     'sha256_restored':item['sha256'], 'max_abs':max(abs(a-b) for a,b in zip(lhs,rhs,strict=True))}
    frontiers = {'native': native/'forced-frontier.f32', 'native_traced': native_trace/'forced-frontier.f32',
                 'reference': ref_plain/'target-logits.f32', 'reference_traced': ref_trace/'target-logits.f32'}
    neutral = sha(frontiers['native'])==sha(frontiers['native_traced'])
    ref_neutral = sha(frontiers['reference'])==sha(frontiers['reference_traced'])
    final_matches = sha(native/'final-head-input.f32')==sha(native_trace/'activation-47-ffn.f32')
    require((neutral,ref_neutral,final_matches)==(review['native_traced_logits_match'],
            review['reference_traced_logits_match'],review['native_traced_residual_matches']), 'observer checks')
    require(re.search(rb'qwen4exp\.ple\.layers\s+arr\[u64,1\]\s+= \[1\]', (new/'reference-cold.stderr').read_bytes()),
            'PLE block excluded from attention/FFN decomposition')
    return dict(original_task='sqlite-with-gcov', turn=8, prompt_tokens=len(turn['prompt_ids']), physical_position=5175,
                first_recorded_token=turn['prefix_ids'][0], windows=[old_receipt,receipt],
                native_restore_control=state, native_logits_observer_neutral=neutral,
                native_traced_final_residual_matches=final_matches, reference_logits_observer_neutral=ref_neutral,
                first_draw={k:distribution(f,turn,sampler,breakers) for k,f in frontiers.items()},
                layers=layer_distances(native_trace,ref_trace) if neutral and ref_neutral and final_matches else None,
                original_task_attempts_added=0, task_quality_measured=False)


if __name__=='__main__':
    print(json.dumps(main(), indent=2, allow_nan=False))
