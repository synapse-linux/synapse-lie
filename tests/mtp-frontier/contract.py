# SPDX-License-Identifier: MIT
"""Diagnostic rejection/ownership contracts; synthetic executor, NOT-INFERENCE."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

binary = sys.argv[1]
executed = []
with tempfile.TemporaryDirectory(prefix='lie-mtp-frontier-') as directory:
    root = Path(directory)
    case = root / 'case.json'
    value = dict(context=512, chunk=16, seed=42, rope='native',
                 prompt_ids=[3, 10, 5], prefix_ids=[193, 194, 195])
    case.write_text(json.dumps(value))
    case.chmod(0o600)
    pin = hashlib.sha256(case.read_bytes()).hexdigest()

    def run(name, fault=None, expected=1, sha=pin, natural_stop=False, penalties=None, continuation=False):
        output = root / name
        env = dict(os.environ)
        if fault:
            env['LIE_FRONTIER_FIXTURE_FAULT'] = fault
        if penalties:
            env['LIE_FRONTIER_EXPECT_PENALTIES'] = penalties
        child = subprocess.run([binary, ':embedded-mtp-fixture:', str(case), sha,
                                str(output), ':embedded-mtp-fixture:'],
                               env=env, capture_output=True, timeout=20)
        assert child.returncode == expected, (name, child.returncode, child.stderr.decode())
        executed.append(name)
        for path in output.glob('*'):
            assert path.stat().st_mode & 0o777 == 0o600
        if expected == 2:
            assert not output.exists()
            return
        public = json.loads(child.stdout)
        assert set(public) == {'capture_valid', 'completed_arms', 'quality_qualified', 'performance_qualified'}
        assert public['quality_qualified'] is False and public['performance_qualified'] is False
        capture = json.loads((output / 'capture.json').read_text())
        assert capture['classification'] == 'NOT-INFERENCE'
        assert capture['capture_valid'] == (expected == 0)
        for name, record in capture['artifacts'].items():
            data = (output / name).read_bytes()
            assert len(data) == record['bytes']
            assert hashlib.sha256(data).hexdigest() == record['sha256']
        if expected == 0:
            if continuation:
                assert capture['continuation_only'] is True
                assert capture['continuation_complete'] is True
                assert capture['continuation_natural_stop'] == natural_stop
                assert capture['completed_arms']==0 and capture['arms']==[]
                assert 'common-frontier.f32' not in capture['artifacts']
                assert 'snapshot_retained_bytes' not in capture
                assert sum(x['emitted'] for x in capture['warmup'])==capture['new_warmup_tokens']
                assert capture['common_frontier_tokens'] == (capture['prompt_count'] +
                    capture['forced_prefix_count'] + capture['new_warmup_tokens'] +
                    capture.get('pre_resume_tokens', 0) + len(capture.get('committed_reasoning_close_ids', [])))
                return
            assert capture['completed_arms'] == 11
            assert capture['same_geometry_repeats_equal'] is True
            assert [a['requested_budget'] for a in capture['arms']] == [1,2,3,4,5,6,7,8,7,1,8]
            if natural_stop:
                assert all(a['stop']==1 and a['emitted']==0 and a['verification_rows']==0 for a in capture['arms'])
                assert not any(a['first_seed_matches_singleton'] for a in capture['arms'])
            else:
                assert all(a['first_seed_matches_singleton'] for a in capture['arms'])
                assert all(a['verification_rows'] == a['requested_budget']-1 for a in capture['arms'])
            assert all(len(a['oracle'])==a['verification_rows'] for a in capture['arms'])
            different=[row['different_elements']for a in capture['arms']for row in a['oracle']]
            assert any(different) if fault=='oracle-row' else not any(different)
            controls=capture['generation_controls']
            assert controls['temperature']==1 and controls['top_k']==20 and controls['top_p']==.95
            if penalties=='standard-dry':
                assert controls['dry_multiplier']==1 and controls['dry_allowed_length']==2
                assert controls['dry_sequence_breakers']==['\n', ':', '"', '*']
            elif penalties=='custom-penalties':
                assert controls['repeat_penalty']==1.25 and controls['repeat_last_n']==32
                assert controls['frequency_penalty']==-.5 and controls['presence_penalty']==.25
                assert controls['dry_allowed_length']==8 and controls['dry_sequence_breakers']==[]
            else:
                assert controls['dry_multiplier']==0 and controls['repeat_penalty']==1
                assert controls['frequency_penalty']==0 and controls['presence_penalty']==0

    run('valid', expected=0)
    run('detected-oracle-difference', fault='oracle-row', expected=0)
    case.chmod(0o400)
    run('valid-read-only-case', expected=0)
    case.chmod(0o600)
    case.write_text(json.dumps(dict(value, warmup_cycles=2)))
    warm_pin = hashlib.sha256(case.read_bytes()).hexdigest()
    run('valid-bounded-warmup', expected=0, sha=warm_pin)
    warmed=json.loads((root/'valid-bounded-warmup/capture.json').read_text())
    assert len(warmed['warmup'])==1 and warmed['new_warmup_tokens']==8
    assert warmed['common_frontier_tokens']==14
    for cycles in (2,32):
        case.write_text(json.dumps(dict(value,warmup_cycles=cycles,continuation_only=True)))
        name='natural-continuation-'+str(cycles)
        run(name,expected=0,sha=hashlib.sha256(case.read_bytes()).hexdigest(),continuation=True)
        capture=json.loads((root/name/'capture.json').read_text())
        assert capture['continuation_cycles']==cycles and capture['new_warmup_tokens']==cycles*8
        assert len(capture['warmup'])==cycles
    case.write_text(json.dumps(dict(value,prompt_ids=[6,10,5],warmup_cycles=32,continuation_only=True)))
    run('natural-continuation-stop',expected=0,natural_stop=True,continuation=True,
        sha=hashlib.sha256(case.read_bytes()).hexdigest())
    capture=json.loads((root/'natural-continuation-stop/capture.json').read_text())
    assert capture['continuation_cycles']==1 and capture['new_warmup_tokens']==0
    legacy = root / 'natural-continuation-32'
    expected_ids = b''.join((legacy / item['output']).read_bytes()
                            for item in json.loads((legacy/'capture.json').read_text())['warmup'])
    for name, first, budget, restore, stopped in [
            ('cold', 3, 253, False, False), ('restored', 3, 253, True, False),
            ('beyond-legacy-bound', 3, 257, True, False),
            ('immediate-stop', 6, 33, True, True), ('after-output-stop', 0, 33, False, True)]:
        data = dict(value, prompt_ids=[first, 10, 5], chunk=2, continuation_only=True,
                    continuation_max_tokens=budget)
        if restore:
            data['restore_prompt_tokens'] = 2
        case.write_text(json.dumps(data))
        pin_for_case = hashlib.sha256(case.read_bytes()).hexdigest()
        name = 'physical-continuation-' + name
        run(name, expected=0, sha=pin_for_case, continuation=True, natural_stop=stopped)
        dst = root/name
        capture = json.loads((dst/'capture.json').read_text())
        assert capture.get('restored_prompt_tokens') == data.get('restore_prompt_tokens')
        ids = (dst/'continuation-output.i32').read_bytes()
        assert len(ids) == 4 * capture['new_warmup_tokens']
        assert capture.get('continuation_terminal_token') == (2047 if stopped else None)
        offset = 0
        for item in capture['warmup']:
            assert item['output_offset_tokens'] == offset
            assert item['requested_tokens'] == min(8, budget-offset)
            assert item['emitted'] <= item['requested_tokens']
            offset += item['emitted']
        if stopped:
            assert offset == 0 if first == 6 else 0 < offset < budget
        else:
            assert offset == budget
            assert ids[:len(expected_ids)] == expected_ids[:len(ids)]
    assert (root/'physical-continuation-cold/continuation-output.i32').read_bytes() == (
        root/'physical-continuation-restored/continuation-output.i32').read_bytes()
    guarded = dict(value, prefix_ids=[], chunk=2, continuation_only=True,
                   continuation_max_tokens=8, require_reasoning_answer=True,
                   require_reasoning_object=True)
    for label, options in [('cold', guarded), ('restored', dict(guarded, restore_prompt_tokens=2))]:
        case.write_text(json.dumps(options))
        name = 'guarded-object-' + label
        run(name, expected=0, sha=hashlib.sha256(case.read_bytes()).hexdigest(), continuation=True)
        capture = json.loads((root/name/'capture.json').read_bytes())
        assert capture['require_reasoning_object'] and capture['require_reasoning_answer']
        assert capture.get('restored_prompt_tokens') == options.get('restore_prompt_tokens')
    for artifact in ('forced-frontier.f32', 'continuation-output.i32'):
        assert (root/'guarded-object-cold'/artifact).read_bytes() == (root/'guarded-object-restored'/artifact).read_bytes()
    delayed = root / 'physical-continuation-after-output-stop'
    before = json.loads((delayed / 'capture.json').read_bytes())
    arrived = before['new_warmup_tokens']
    data = dict(value, prompt_ids=[0, 10, 5], chunk=2, continuation_only=True,
                continuation_max_tokens=33, resume_terminal_id=2047, resume_after_tokens=arrived)
    for name, boundary, expected in [('resume-after-stop', arrived, 0),
                                     ('wrong-stop-position', arrived - 1, 1),
                                     ('late-stop-position', arrived + 1, 1)]:
        case.write_text(json.dumps(dict(data, resume_after_tokens=boundary)))
        run(name, expected=expected, sha=hashlib.sha256(case.read_bytes()).hexdigest(),
            continuation=True, natural_stop=True)
    resumed = root / 'resume-after-stop'
    after = json.loads((resumed / 'capture.json').read_bytes())
    assert after['pre_resume_tokens'] == arrived
    assert after['sampled_terminal_before_resume'] == before['continuation_terminal_token']
    assert after['resume_position'] == before['common_frontier_tokens']
    assert (resumed / 'pre-resume-output.i32').read_bytes() == (delayed / 'continuation-output.i32').read_bytes()
    assert (resumed / 'terminal-frontier.f32').read_bytes() == (resumed / 'resumed-frontier.f32').read_bytes()
    for remaining in (1, 8, 17, 26):
        data = dict(value, context=32, prompt_ids=[3] * (32-len(value['prefix_ids'])-remaining),
                    continuation_only=True, continuation_max_tokens=remaining)
        case.write_text(json.dumps(data))
        name = f'continuation-at-capacity-{remaining}'
        run(name, expected=0, sha=hashlib.sha256(case.read_bytes()).hexdigest(), continuation=True)
        capture = json.loads((root/name/'capture.json').read_bytes())
        assert capture['common_frontier_tokens'] == 32 and capture['new_warmup_tokens'] == remaining
    case.write_text(json.dumps(dict(value, context=32, prompt_ids=[3]*13, warmup_cycles=2,
                                    continuation_only=True)))
    run('cycles-at-capacity', expected=0, sha=hashlib.sha256(case.read_bytes()).hexdigest(), continuation=True)
    assert json.loads((root/'cycles-at-capacity/capture.json').read_bytes())['common_frontier_tokens'] == 32
    for name,change in {
        'nonboolean':dict(warmup_cycles=2,continuation_only=1),
        'no-budget':dict(continuation_only=True),
        'zero-budget':dict(warmup_cycles=0,continuation_only=True),
        'over-budget':dict(warmup_cycles=33,continuation_only=True),
        'oracle-conflict':dict(warmup_cycles=2,continuation_only=True,independent_prefix_oracle=True),
        'tokens-and-cycles':dict(continuation_only=True,warmup_cycles=1,continuation_max_tokens=2),
        'tokens-without-continuation':dict(continuation_max_tokens=2),
        'resume-count-without-stop':dict(continuation_only=True,continuation_max_tokens=8,resume_after_tokens=1),
        'resume-outside-budget':dict(continuation_only=True,continuation_max_tokens=8,resume_terminal_id=1,resume_after_tokens=8),
        'resume-after-negative':dict(continuation_only=True,continuation_max_tokens=8,resume_terminal_id=1,resume_after_tokens=-1),
        'tokens-zero':dict(continuation_only=True,continuation_max_tokens=0),
        'tokens-oversize':dict(continuation_only=True,continuation_max_tokens=4097,context=8192),
        'tokens-outside-context':dict(continuation_only=True,continuation_max_tokens=507),
        'prefix-fills-context':dict(context=32,prompt_ids=[3]*29,continuation_only=True,continuation_max_tokens=1),
        'frontier-arms-without-room':dict(context=32,prompt_ids=[3]*13),
        'tokens-fraction':dict(continuation_only=True,continuation_max_tokens=1.5),
    }.items():
        case.write_text(json.dumps(dict(value,**change)))
        run('reject-continuation-'+name,expected=2,sha=hashlib.sha256(case.read_bytes()).hexdigest())
    case.write_text(json.dumps(dict(value, independent_prefix_oracle=True)))
    independent_pin = hashlib.sha256(case.read_bytes()).hexdigest()
    run('valid-independent-cold-prefix', expected=0, sha=independent_pin)
    case.write_text(json.dumps(dict(value, warmup_cycles=2, independent_prefix_oracle=True)))
    independent_pin = hashlib.sha256(case.read_bytes()).hexdigest()
    run('valid-independent-warm-prefix', expected=0, sha=independent_pin)
    run('detect-independent-prefix-difference', fault='independent-prefix', expected=0, sha=independent_pin)
    for name in ('valid-independent-cold-prefix', 'valid-independent-warm-prefix', 'detect-independent-prefix-difference'):
        independent=json.loads((root/name/'capture.json').read_text())
        oracle=independent['independent_prefix_oracle']
        assert oracle['rebuilt_without_state_restore'] and oracle['comparison_complete']
        assert oracle['restored_state_first_forward_checked']
        assert oracle['forced_generated_tokens']==(0 if 'cold' in name else 8)
        for phase in ('before_warmup','after_warmup','after_confirmed_seed'):
            delta=oracle[phase]
            assert delta['different_elements']==(1 if name.startswith('detect-') else 0)
            assert delta['max_abs']==(.5 if name.startswith('detect-') else 0.)
    case.write_text(json.dumps(dict(value, prompt_ids=[6,10,5], independent_prefix_oracle=True)))
    run('valid-independent-natural-stop', expected=0, natural_stop=True,
        sha=hashlib.sha256(case.read_bytes()).hexdigest())
    terminal=json.loads((root/'valid-independent-natural-stop/capture.json').read_text())
    assert terminal['independent_prefix_oracle']['comparison_complete']
    assert not terminal['independent_prefix_oracle']['restored_state_first_forward_checked']
    assert 'after_confirmed_seed' not in terminal['independent_prefix_oracle']
    restored = dict(value, chunk=2, independent_prefix_oracle=True, restore_prompt_tokens=2)
    case.write_text(json.dumps(restored))
    restore_pin = hashlib.sha256(case.read_bytes()).hexdigest()
    run('restore-prompt-prefix', expected=0, sha=restore_pin)
    capture = json.loads((root/'restore-prompt-prefix'/'capture.json').read_bytes())
    assert capture['restored_prompt_tokens'] == 2 and capture['restored_prompt_state_bytes'] > 0
    assert capture['independent_prefix_oracle']['before_warmup']['different_elements'] == 0
    run('partial-restore-failure', fault='partial-restore', sha=restore_pin)
    for why, change in [('no-oracle', dict(independent_prefix_oracle=False)),
                        ('unaligned', dict(restore_prompt_tokens=1)),
                        ('entire-prompt', dict(restore_prompt_tokens=3, chunk=1)),
                        ('negative', dict(restore_prompt_tokens=-1)),
                        ('boolean', dict(restore_prompt_tokens=True))]:
        case.write_text(json.dumps(dict(restored, **change)))
        run('invalid-restore-'+why, expected=2, sha=hashlib.sha256(case.read_bytes()).hexdigest())
    case.write_text(json.dumps(dict(value, independent_prefix_oracle=1)))
    run('reject-nonboolean-independent-mode', expected=2, sha=hashlib.sha256(case.read_bytes()).hexdigest())
    standard_dry=['--dry-multiplier','1','--dry-base','1.75',
                  '--dry-allowed-length','2','--dry-penalty-last-n','64']
    no_quote=standard_dry+['--dry-sequence-breaker','\n','--dry-sequence-breaker',':',
                          '--dry-sequence-breaker','*']
    case.write_text(json.dumps(dict(value,warmup_cycles=2,continuation_only=True,penalty_argv=no_quote)))
    run('natural-continuation-no-quote',expected=0,continuation=True,penalties='no-quote-dry',
        sha=hashlib.sha256(case.read_bytes()).hexdigest())
    capture=json.loads((root/'natural-continuation-no-quote/capture.json').read_text())
    assert capture['generation_controls']['dry_sequence_breakers']==['\n',':','*']
    case.write_text(json.dumps(dict(value, independent_prefix_oracle=True, penalty_argv=standard_dry)))
    run('valid-standard-dry-all-oracles', expected=0, penalties='standard-dry',
        sha=hashlib.sha256(case.read_bytes()).hexdigest())
    custom=['--dry-multiplier','1','--dry-base','1.75','--dry-allowed-length','8',
            '--dry-penalty-last-n','64','--dry-sequence-breaker','none',
            '--repeat-penalty','1.25','--repeat-last-n','32',
            '--frequency-penalty','-0.5','--presence-penalty','0.25']
    case.write_text(json.dumps(dict(value, warmup_cycles=2, independent_prefix_oracle=True, penalty_argv=custom)))
    run('valid-custom-penalties-all-oracles', expected=0, penalties='custom-penalties',
        sha=hashlib.sha256(case.read_bytes()).hexdigest())
    invalid_penalties={
        'type': '--dry-multiplier 1',
        'odd': ['--dry-multiplier'],
        'unknown': ['--model','ignored'],
        'typed-value': ['--dry-multiplier',True],
        'embedded-nul': ['--dry-multiplier','1\x00ignored'],
        'bad-numeric': ['--dry-multiplier','nan'],
        'too-many': ['--dry-multiplier','1']*33,
    }
    for name,args in invalid_penalties.items():
        case.write_text(json.dumps(dict(value, penalty_argv=args)))
        run('reject-penalties-'+name, expected=2, sha=hashlib.sha256(case.read_bytes()).hexdigest())
    case.write_text(json.dumps(value))
    for fault in ('nan', 'missing', 'trace-nan', 'restore', 'repeat-output', 'repeat-row', 'position'):
        run('reject-' + fault, fault=fault)
    run('bad-sha', expected=2, sha='0' * 64)
    case.write_text(json.dumps(dict(value, prefix_ids=[True])))
    run('bad-id', expected=2, sha=hashlib.sha256(case.read_bytes()).hexdigest())
    case.write_text(json.dumps(value) + ' []')
    run('trailing-data', expected=2, sha=hashlib.sha256(case.read_bytes()).hexdigest())
print(f'MTP frontier capture contracts passed ({len(executed)} cases); NOT-INFERENCE.')
