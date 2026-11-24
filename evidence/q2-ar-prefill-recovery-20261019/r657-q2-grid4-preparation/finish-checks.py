# SPDX-License-Identifier: MIT
"""Masked preflight and deliberate capability refusals; no GPU execution."""
import json,shlex,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-grid4-r657'
def run(name,argv):
    with (H/(name+'.stdout.log')).open('xb') as out,(H/(name+'.stderr.log')).open('xb') as err:
        code=subprocess.run(argv,cwd=R,stdout=out,stderr=err).returncode
    return dict(name=name,argv=argv,actual_exit_code=code)
rows=[]
row=run('masked-build-info',[str(B/'lie-q2-grid4-qualify'),'--build-info']);rows.append(row)
assert row['actual_exit_code']==0
info=json.loads((H/'masked-build-info.stdout.log').read_bytes())
assert info['synthetic'] and not info['model_inference'] and info['operator']=='q2-grid4'
assert info['target']=='gfx1151' and not info['performance_assessed']
compiles=json.loads((B/'compile_commands.json').read_bytes())
entry,=[x for x in compiles if x['file'].endswith('/q2-grid4-probe.hip')]
args=shlex.split(entry['command']);clean=[];skip=False
for i,a in enumerate(args):
    if skip:skip=False;continue
    if a in ['-o','-MF','-MT','-MQ']:skip=True;continue
    if a in ['-c','-MD','-MMD']:continue
    clean.append(a)
clean.extend(['-fsyntax-only','-ferror-limit=1'])
expected=[('missing-private-capability',[a.replace('-DLIE_Q2_GRID4_PRIVATE_QUALIFIER=1','-DLIE_Q2_GRID4_PRIVATE_QUALIFIER=0') for a in clean],
           'private qualification, not normal dispatch'),
          ('mixed-private-axis',clean+['-DLIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC=1'],
           'Do not combine the private grid permutation with another Q2 axis')]
for name,argv,message in expected:
    row=run(name,argv);rows.append(row)
    assert row['actual_exit_code']==1 and message in (H/(name+'.stderr.log')).read_text()
row=run('wrong-target',['cmake','-S','tools/qualification/q2_grid4','-B',str(H/'wrong-target-configure'),
    '-DCMAKE_HIP_ARCHITECTURES=gfx1100']);rows.append(row)
assert row['actual_exit_code']==1 and 'requires gfx1151' in (H/'wrong-target.stderr.log').read_text()
(H/'capability-checks.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
    masked_preflight=info,expected_compile_configure_refusals=3,commands=rows),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,masked_preflight=True,expected_refusals=3)))
