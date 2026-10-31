# SPDX-License-Identifier: MIT
"""Exercise wrong-map mutants and private capability/configuration refusals."""
import json,resource,shlex,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-reuse4-r659';Q=R/'tools/qualification'
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
receipts=[]
header=(Q/'q2-reuse4-map.h').read_text()
mutants=[('always-native','if (lie_q2_reuse4_group(tiles, group, live))','if (false)'),
         ('always-grouped','if (lie_q2_reuse4_group(tiles, group, live))','if (true)'),
         ('wrong-expert-width','UINT32_C(65535)','UINT32_C(4294967295)'),
         ('coordinate-dependent-decision','if (lie_q2_reuse4_group(tiles, group, live))',
             'if ((x & 1) && lie_q2_reuse4_group(tiles, group, live))')]
for label,old,new in mutants:
    assert old in header
    d=H/('mutant-'+label);d.mkdir(exist_ok=False)
    (d/'q2-reuse4-map.h').write_text(header.replace(old,new))
    (d/'test.c').write_bytes((Q/'test-q2-reuse4-map.c').read_bytes())
    argv=['cc','-std=c17','-O2','-UNDEBUG','-I'+str(d),'-I'+str(Q),str(d/'test.c'),'-o',str(d/'test')]
    child=subprocess.run(argv,capture_output=True,text=True)
    (d/'compile.log').write_text(child.stdout+child.stderr);assert child.returncode==0
    child=subprocess.run([str(d/'test')],capture_output=True,text=True,timeout=30)
    (d/'run.log').write_text(child.stdout+child.stderr);assert child.returncode!=0
    receipts.append(dict(case=label,compile_exit_code=0,actual_exit_code=child.returncode,
        expected_refusal=True,source=str((d/'q2-reuse4-map.h').relative_to(R))))
commands=json.loads((B/'compile_commands.json').read_bytes())
record,=[x for x in commands if x['file'].endswith('q2-reuse4-probe.hip')]
argv=shlex.split(record['command']);out=argv.index('-o');del argv[out:out+2]
argv[argv.index('-c')]='-fsyntax-only'
for label,remove,add in [('missing-private-capability','-DLIE_Q2_REUSE4_PRIVATE_QUALIFIER=1',None),
                         ('mixed-private-axis',None,'-DLIE_Q2_GRID4_PRIVATE_QUALIFIER=1')]:
    cmd=list(argv)
    if remove:cmd.remove(remove)
    if add:cmd.insert(1,add)
    child=subprocess.run(cmd,capture_output=True,text=True,timeout=90)
    (H/(label+'.stdout.log')).write_text(child.stdout)
    (H/(label+'.stderr.log')).write_text(child.stderr)
    assert child.returncode!=0 and '#error' in child.stderr
    receipts.append(dict(case=label,argv=cmd,actual_exit_code=child.returncode,expected_refusal=True))
cmd=['cmake','-G','Ninja','-S',str(Q/'q2_reuse4'),'-B',str(H/'wrong-target-configure'),
    '-DCMAKE_HIP_ARCHITECTURES=gfx1100']
child=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
(H/'wrong-target.stdout.log').write_text(child.stdout);(H/'wrong-target.stderr.log').write_text(child.stderr)
assert child.returncode!=0 and 'requires gfx1151' in child.stderr
receipts.append(dict(case='wrong-target',argv=cmd,actual_exit_code=child.returncode,expected_refusal=True))
out=dict(passed=True,GPU_used=False,wrong_map_mutants=4,private_capability_refusals=2,
    wrong_target_refusals=1,cases=receipts)
(H/'refusal-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
