# SPDX-License-Identifier: MIT
"""Compile private matched scalar loaders using the reached parent's recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--attempt', type=int, required=True)
args = parser.parse_args()
assert args.attempt > 0
B = R/f'build/q2-panel-native-decode-r561-hip{args.attempt}'
A = H/f'HIP-attempt{args.attempt}'
read = lambda p: json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in (
    'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
cpu = read(H/'CPU-receipt.json')
assert cpu['passed'] and cpu['normal_and_sanitized_cases'] == 4
for name, digest in (cpu['source_sha256'] | cpu['retained_source_sha256']).items():
    assert sha(R/name) == digest, name
assert not B.exists() and not A.exists(), 'Preserve prior compiler attempts'
B.mkdir()
A.mkdir()
(B/'tmp').mkdir()
os.environ['TMPDIR'] = str(B/'tmp')
commands = []


def run(label, argv, expected=0):
    argv = list(map(str, argv))
    with (A/(label+'.log')).open('xb') as out:
        p = subprocess.run(argv, cwd=R, stdout=out, stderr=subprocess.STDOUT,
                           timeout=600)
    commands.append(dict(label=label, argv=argv, actual_exit_code=p.returncode,
                         expected_exit_code=expected))
    (A/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    print(label, p.returncode, flush=True)
    if p.returncode != expected:
        raise SystemExit(p.returncode or 1)


provider = R/'build/q2-iq2-feature-normal-r393/provider-build'
recipe_text = subprocess.check_output(['ninja', '-C', str(provider), '-t', 'commands'], text=True)
recipes = [shlex.split(s) for s in recipe_text.splitlines()
           if s.endswith('/kernels/hip/qwen_flash/moe_vector.hip') and ' -c ' in s]
assert len(recipes) == 1
base = recipes[0]
assert '--offload-arch=gfx1151' in base and '-std=c++20' in base
assert '-ffast-math' in base and '-fno-finite-math-only' in base
run('compiler-version', [base[0], '--version'])
run('prepare-source', ['python3', '-B', R/'tools/qualification/prepare-q2-panel-native-dot.py', B])
source = R/'tools/qualification/q2-panel-native-decode-probe.hip'
for role, variant in [('control', 0), ('candidate', 1)]:
    argv = base.copy()
    argv[argv.index('-c')+1] = str(source)
    argv[argv.index('-o')+1] = str(B/(role+'.o'))
    argv[argv.index('-MF')+1] = str(B/(role+'.d'))
    argv[argv.index('-MT')+1] = role+'.o'
    argv += ['-I'+str(B), '-DLIE_Q2_PANEL_NATIVE_VARIANT='+str(variant)]
    run('compile-'+role, argv)
for role, define, message in [('missing', [], 'Select exactly one private control/candidate loader'),
                              ('invalid', ['-DLIE_Q2_PANEL_NATIVE_VARIANT=2'], 'Invalid private Q2 loader variant')]:
    argv = base.copy()
    argv[argv.index('-c')+1] = str(source)
    for option in ['-o', '-MF', '-MT']:
        at = argv.index(option)
        del argv[at:at+2]
    argv.remove('-MD')
    argv += ['-I'+str(B), '-fsyntax-only'] + define
    run('refuse-'+role, argv, 1)
    assert message in (A/('refuse-'+role+'.log')).read_text()
parent = R/'build/q2-panel-short-policy-r558/libgufo_qwen38_flash_next.a'
with (B/'selected-parent.o').open('xb') as out:
    subprocess.run(['ar', 'p', str(parent), 'moe_vector.hip.o'], stdout=out, check=True)
record = dict(passed=True, GPU_used=False, GPU_numerics_qualified=False,
    model_inference=False, normal_default_changed=False, model_memory_saving_bytes=0,
    CPU_receipt_sha256=sha(H/'CPU-receipt.json'),
    compiler=dict(path=base[0], sha256=sha(Path(base[0])),
                  version_log=str((A/'compiler-version.log').relative_to(R))),
    original_recipe=base, target='gfx1151', language='C++20',
    parent_archive=dict(path=str(parent.relative_to(R)), sha256=sha(parent),
                        member='moe_vector.hip.o'),
    build=str(B.relative_to(R)), attempt=args.attempt,
    commands=str((A/'commands.json').relative_to(R)),
    objects={role:dict(path=str((B/name).relative_to(R)), sha256=sha(B/name))
             for role, name in [('control', 'control.o'), ('candidate', 'candidate.o'),
                                ('selected_parent', 'selected-parent.o')]},
    source_sha256=cpu['source_sha256'] | cpu['retained_source_sha256'],
    build_script_sha256=sha(Path(__file__)), future_grant=False)
body=json.dumps(record, indent=2)+'\n'
(A/'receipt.json').write_text(body)
(H/'HIP-receipt.json').write_text(body)
print(json.dumps(dict(passed=True, GPU_used=False, compiled_loaders=2,
                     rejecting_configuration_checks=2)), flush=True)
