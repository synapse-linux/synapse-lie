# SPDX-License-Identifier: MIT
"""Demonstrate/fix the isolated oracle's reduced-activation coverage gap on CPU."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('phase',choices=('initial','corrected'))
phase=parser.parse_args().phase
assert all(os.environ.get(k)=='-1'for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
OUT=HOME/('activation-input-'+phase+'-controls');OUT.mkdir(exist_ok=False)
header=ROOT/'tools/qualification/qwen_f32_stack_oracle.h'
unit=ROOT/'tests/test_qwen_f32_stack_oracle.c'
client=ROOT/'tools/qualification/qwen_f32_stack_gpu.c'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=subprocess.check_output(['git','show','8b7a487c4:tools/qualification/qwen_f32_stack_oracle.h'],cwd=ROOT)
if phase=='initial':assert header.read_bytes()==old
else:assert header.read_bytes()!=old
rows=[]
def run(name,argv,expected=0):
    with(OUT/(name+'.stdout')).open('xb')as out,(OUT/(name+'.stderr')).open('xb')as err:
        result=subprocess.run(argv,cwd=ROOT,stdout=out,stderr=err,timeout=120)
    rows.append(dict(name=name,argv=list(map(str,argv)),actual_exit_code=result.returncode,
                     expected_exit_code=expected))
    (OUT/'commands.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert result.returncode==expected,name
    return(OUT/(name+'.stdout')).read_text()
cc=shutil.which('cc');assert cc
flags=[cc,'-std=c17','-g','-Wall','-Wextra','-Werror','-fno-fast-math','-ffp-contract=off',
       '-Iinclude','-Itools/qualification']
run('normal-compile',[*flags,'-O2',unit,'-lm','-o',OUT/'oracle-normal'])
text=run('normal-run',[OUT/'oracle-normal'],expected=1 if phase=='initial'else 0)
observed=[json.loads(line)for line in text.splitlines()if line.startswith('{')]
assert len(observed)==1 and observed[0]['deliberate_F16_input_transform']is True
if phase=='initial':
    assert observed[0]['changed_input_values']==0
    assert observed[0]['checker_accepted_wrong_input_precision']is True
    assert '!narrowed_accepted'in(OUT/'normal-run.stderr').read_text()
else:
    assert observed[0]['changed_input_values']>0
    assert observed[0]['checker_accepted_wrong_input_precision']is False
    run('sanitized-compile',[*flags,'-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
        '-fno-pie','-no-pie',unit,'-lm','-o',OUT/'oracle-sanitized'])
    sanitized=run('sanitized-run',[OUT/'oracle-sanitized'])
    assert [json.loads(s)for s in sanitized.splitlines()if s.startswith('{')]==observed
    run('current-GPU-client-object',[*flags,'-O2','-c',client,'-o',OUT/'actual-GPU-client.o'])
    symbols=run('current-GPU-client-imports',['nm','-u',OUT/'actual-GPU-client.o'])
    imports={line.split()[-1]for line in symbols.splitlines()if line.split()and line.split()[-1].startswith('lie_')}
    base_path=HOME/'numerical-client-link-preparation.json'
    base=json.loads(base_path.read_bytes());assert imports==set(base['required_project_symbols'])
    updated=dict(base)
    updated.update(schema='lie.original-F32-numerical-client-current-link-preparation.v1',
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        previous_preparation_sha256=sha(base_path),
        oracle_source_sha256=sha(header),fixture_source_sha256=sha(client),
        compiled_C17_object_sha256=sha(OUT/'actual-GPU-client.o'),
        activation_input_F16_transform_discriminated_on_CPU=True,
        original_private_loader_changed=False,actual_client_linked=False,
        actual_remote_build_executed=False,GPU_used=False)
    with(HOME/'numerical-client-activation-link-preparation.json').open('x')as target:
        json.dump(updated,target,indent=2);target.write('\n')
record=dict(schema='lie.original-F32-activation-input-oracle-control.v1',phase=phase,
    command_results=rows,source_sha256={str(p.relative_to(ROOT)):sha(p)for p in(header,unit,client)},
    old_oracle_commit='8b7a487c4',old_oracle_header_sha256=hashlib.sha256(old).hexdigest(),
    diagnostic=observed[0],initial_gap_demonstrated=phase=='initial',
    corrected_normal_and_ASan_UBSan_passed=phase=='corrected',
    actual_GPU_client_recompiled=phase=='corrected',actual_client_linked=False,
    original_model_payload_read=False,GPU_used=False,
    active_Mini_or_kernel_changed=False,quality_or_performance_qualified=False,future_grant=False)
with(HOME/('activation-input-'+phase+'-result.json')).open('x')as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(phase=phase,initial_unit_exit_code=rows[1]['actual_exit_code'],
    diagnostic=observed[0],GPU_used=False,actual_client_linked=False)))
