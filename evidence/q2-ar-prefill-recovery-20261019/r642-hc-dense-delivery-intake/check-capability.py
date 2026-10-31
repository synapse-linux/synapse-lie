# SPDX-License-Identifier: MIT
"""Check target legality with a native control and a separate supported target.

There is no GPU launch, model read, linked product or performance claim.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
COMPILER = Path('/opt/rocm/llvm/bin/clang++')
OBJDUMP = Path('/opt/rocm/llvm/bin/llvm-objdump')
SOURCE = H / 'direct-lds.hip'
assert len(sys.argv) in (2, 3)
INSPECT_ONLY = len(sys.argv) == 3
if INSPECT_ONLY:
    assert sys.argv[2] == '--inspect-only'
O = H / sys.argv[1]
if not INSPECT_ONLY:
    O.mkdir()
env = dict(os.environ, ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1',
           CUDA_VISIBLE_DEVICES='-1')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if INSPECT_ONLY:
    records = json.loads((O / 'actual-command-results.json').read_bytes())
    for record in records:
        path = O / (record['name'] + '.o')
        assert path.exists() == record['object_present']
        if path.exists():
            assert sha(path) == record['object_sha256']
else:
    records = []
    for name, arch, direct in [('native-gfx1151', 'gfx1151', 0),
                               ('direct-gfx1151', 'gfx1151', 1),
                               ('direct-gfx942', 'gfx942', 1)]:
        output = O / (name + '.o')
        assert not output.exists(), 'Never silently replace a probe object'
        argv = [str(COMPILER), '-x', 'hip', '-std=c++20', '-O2',
                '--offload-device-only', '--offload-arch=' + arch,
                '-DLIE_PROBE_DIRECT=' + str(direct), '-c', str(SOURCE),
                '-o', str(output)]
        run = subprocess.run(argv, cwd=R, env=env, capture_output=True, timeout=120)
        (O / (name + '.stdout')).write_bytes(run.stdout)
        (O / (name + '.stderr')).write_bytes(run.stderr)
        record = dict(name=name, target=arch, direct_builtin=bool(direct),
                      argv=argv, actual_exit_code=run.returncode,
                      object_present=output.exists())
        if output.exists():
            record['object_sha256'] = sha(output)
        records.append(record)
        (O / 'actual-command-results.json').write_text(
            json.dumps(records, indent=2) + '\n')

assert records[0]['actual_exit_code'] == 0
assert records[1]['actual_exit_code'] != 0
assert not records[1]['object_present']
diagnostic = (O / 'direct-gfx1151.stderr').read_text()
assert 'vmem-to-lds-load-insts' in diagnostic, diagnostic
assert records[2]['actual_exit_code'] == 0
raw = O / 'direct-gfx942.raw-verified.hsaco'
assert not raw.exists()
bundler = COMPILER.parent / 'clang-offload-bundler'
unbundle_argv = [str(bundler), '--unbundle', '--type=o',
                '--targets=hipv4-amdgcn-amd-amdhsa--gfx942',
                '--input=' + str(O / 'direct-gfx942.o'), '--output=' + str(raw)]
unbundle = subprocess.run(unbundle_argv, cwd=R, env=env,
                          capture_output=True, timeout=30)
(O / 'raw-unbundle.stdout').write_bytes(unbundle.stdout)
(O / 'raw-unbundle.stderr').write_bytes(unbundle.stderr)
assert unbundle.returncode == 0 and raw.read_bytes().startswith(b'\x7fELF')
run = subprocess.run([str(OBJDUMP), '--disassemble', '--mcpu=gfx942', str(raw)],
                     cwd=R, env=env, capture_output=True, timeout=30)
(O / 'direct-gfx942.raw-verified.disassembly.txt').write_bytes(run.stdout)
(O / 'direct-gfx942.raw-verified.disassembly.stderr').write_bytes(run.stderr)
assert run.returncode == 0
assert b'<lie_probe_direct_lds>' in run.stdout
assert b'global_load_lds' in run.stdout or re.search(rb'buffer_load_dword[^\n]*\blds\b', run.stdout)
result = dict(passed=True, GPU_used=False, model_inference=False,
              performance_assessed=False, supported_target_executed=False,
              target='gfx1151', direct_to_LDS_admissible=False,
              ordinary_control_compiles=True,
              separate_gfx942_compilation_control_passes=True,
              gfx1151_refusal_matches_missing_target_feature=True,
              source_sha256=sha(SOURCE), compiler_sha256=sha(COMPILER),
              actual_commands=records, disassembler_exit_code=run.returncode,
              unbundle_argv=unbundle_argv, unbundler_exit_code=unbundle.returncode,
              supported_target_raw_image_sha256=sha(raw),
              compilation_repeated_for_reader_fix=False if INSPECT_ONLY else True,
              normal_default_changed=False, new_GPU_window=False)
with (O / 'capability-result.json').open('x') as output:
    output.write(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['passed', 'GPU_used', 'target',
                                      'direct_to_LDS_admissible']}))
