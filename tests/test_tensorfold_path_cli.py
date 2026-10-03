# SPDX-License-Identifier: MIT
"""Native CLI parser/refusal checks only; never creates a model or device."""
from pathlib import Path
import os
import json
import subprocess
import sys
import tempfile

binary, root, fixture, direct = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix='tensorfold-cli-', dir=root) as temporary:
    directory = Path(temporary)
    tokens = directory / 'tokens'
    tokens.write_text('1 2\n')
    output = directory / 'refused.jsonl'
    base = [binary, '--root', root, '--model', '/not-a-model', '--tokens', str(tokens), '--output', str(output)]
    cases = [['--temperature', 'nan'], ['--top-p', '1.1'], ['--top-k', '-1'], ['--seed', '18446744073709551616'],
             ['--concurrency', '0'], ['--slots', '9'], ['--depth', '16'], ['--repetitions', '0'],
             ['--context', '1'], ['--output-tokens', '4294967295'], ['--unknown', '1'],
             ['--drafts', 'true'], ['--drafts', 'ON'], ['--drafts', 'on', '--depth', '0'], ['--drafts'],
             ['--engine-version','v0.6.0'], ['--source-root','relative'], ['--vision','true'],
             ['--vision','on','--slots','1'], ['--idle-ms','60001'], ['--token-sequence','/not-sequence'],
             ['--workload-plan','/not-plan']]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LC_ALL='C', ASAN_OPTIONS='detect_leaks=1')
    for extra in cases:
        result = subprocess.run(base + extra, capture_output=True, env=env, timeout=15)
        assert result.returncode == 2, (extra, result.returncode, result.stderr)
        assert not output.exists()
    for bad in ['-1', '2147483648', '1 garbage']:
        tokens.write_text(bad)
        result = subprocess.run(base, capture_output=True, env=env, timeout=15)
        assert result.returncode == 2 and not output.exists(), (bad, result.returncode, result.stderr)
    tokens.write_text('1 2\n')
    sequence=directory/'sequence'
    sequence_base=[binary,'--root',root,'--model','/not-a-model','--token-sequence',str(sequence),
                   '--output',str(output),'--context','64','--slots','2','--output-tokens','4',
                   '--warmups','0','--repetitions','1']
    for invalid in ['', 'relative\n', str(tokens)+'\n'+str(tokens)+'\n', '/not-a-token-file\n', str(tokens)+'\0\n']:
        sequence.write_text(invalid)
        result=subprocess.run(sequence_base,capture_output=True,env=env,timeout=15)
        assert result.returncode==2 and not output.exists(), (invalid,result.returncode,result.stderr)
    plan=directory/'plan.tsv'
    valid_fields=['fixture',str(tokens),'4','2','1','18446744073709551615','0','0']
    plan_base=[binary,'--root',root,'--model','/not-a-model','--workload-plan',str(plan),'--output',str(output),
               '--context','64','--slots','2']
    invalid_plans=['','\t'.join(valid_fields[:-1])+'\n','\t'.join(valid_fields)+'\t9\n',
                   '\t'.join(['bad"label']+valid_fields[1:])+'\n']
    for index,value in [(2,'0'),(3,'3'),(4,'nan'),(5,'18446744073709551616'),(6,'2'),(7,'60001')]:
        fields=valid_fields.copy();fields[index]=value;invalid_plans.append('\t'.join(fields)+'\n')
    for invalid in invalid_plans:
        plan.write_text(invalid)
        result=subprocess.run(plan_base,capture_output=True,env=env,timeout=15)
        assert result.returncode==2 and not output.exists(),(invalid,result.returncode,result.stderr)
    fixture_env = dict(env, ASAN_OPTIONS='detect_leaks=0')  # CPython/process-lifetime fixture only.
    for entry in [[binary], [sys.executable, '-B', direct]]:
        for drafts,version,vision in [('on','v0.6.1','on'), ('off','v0.6.1','on'),
                                     ('on','v0.3.6.3','off'), ('off','v0.3.6.3','off')]:
            argv = entry + ['--root', fixture, '--model', '/fixture', '--tokens', str(tokens), '--output', str(output),
                            '--context', '64', '--slots', '2', '--depth', '6', '--concurrency', '2',
                            '--output-tokens', '4', '--warmups', '0', '--repetitions', '1', '--temperature', '1',
                            '--seed', '18446744073709551615', '--drafts', drafts,
                            '--engine-version',version,'--vision',vision,'--source-root',fixture]
            result = subprocess.run(argv, capture_output=True, env=fixture_env, timeout=15)
            assert result.returncode == 0, (entry, drafts, result.returncode, result.stderr)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            assert rows[0]['fixture'] == rows[2]['fixture'] == 'CPU_ONLY_NO_MODEL'
            assert rows[0]['source_version']==version and rows[0]['vision']==(vision=='on')
            assert rows[2]['draft'] == (drafts == 'on') and rows[-1]['exit_code'] == 0
            output.unlink()
        sequence.write_text(str(tokens)+'\n'+str(tokens)+'\n')
        argv=entry+['--root',fixture,'--model','/fixture','--token-sequence',str(sequence),'--output',str(output),
                    '--context','64','--slots','2','--depth','6','--concurrency','2','--output-tokens','4',
                    '--warmups','0','--repetitions','2','--temperature','1','--seed','18446744073709551615',
                    '--drafts','on','--engine-version','v0.6.1','--vision','on','--source-root',fixture]
        result=subprocess.run(argv,capture_output=True,env=fixture_env,timeout=15)
        assert result.returncode==0,(entry,result.returncode,result.stderr)
        rows=[json.loads(line) for line in output.read_text().splitlines()]
        assert len([r for r in rows if r.get('fixture')=='CPU_ONLY_NO_MODEL'])==3 and rows[-1]['exit_code']==0
        output.unlink()
        plan.write_text('\t'.join(valid_fields)+'\n'+'\t'.join(['second']+valid_fields[1:])+'\n')
        argv=entry+['--root',fixture,'--model','/fixture','--workload-plan',str(plan),'--output',str(output),
                    '--context','64','--slots','2','--depth','6','--drafts','on','--source-root',fixture]
        result=subprocess.run(argv,capture_output=True,env=fixture_env,timeout=15)
        assert result.returncode==0,(entry,result.returncode,result.stderr)
        rows=[json.loads(line) for line in output.read_text().splitlines()]
        assert [r['workload'] for r in rows if r.get('event')=='trial_begin']==['fixture','second']
        assert rows[-1]['exit_code']==0
        output.unlink()
print('Complete-path CLI: 40 refusals, 8 profile transfers, 2 token-sequence and 2 plan transfers PASS (CPU FIXTURE ONLY; NO MODEL OR GPU)')
