# SPDX-License-Identifier: MIT
"""Reuse the exact post-measurement three-image wrapper; relink only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
B = R / 'build/hc-up-panel-normal8k-r649'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
normal = read(E / 'r648-hc-up-panel-normal-preparation/build-receipt.json')
proof = read(E / 'r648-hc-up-panel-normal-preparation/preparation-verification.json')
capture = read(E / 'r646-hc-up-panel-model8k/capture-build-receipt.json')
selected = read(E / 'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
assert normal['passed'] and proof['passed'] and capture['passed']
for path, digest in proof['source_sha256'].items():
    assert sha(R / path) == digest, path
for record in [normal, selected]:
    for pin in [*record['archives'].values(), *record['binaries'].values()]:
        assert sha(R / pin['path']) == pin['sha256']
wrapper = R / capture['wrapper_object']['path']
assert sha(wrapper) == capture['wrapper_object']['sha256']
recipe = normal['link_commands']['captured']
argv = list(recipe['argv'])
old = str(R / 'build/q2-indexer-carry-normal-r406/indexer-carry-normal-main.o')
assert argv.count(old) == 1
argv[argv.index(old)] = str(wrapper)
B.mkdir(exist_ok=False)
argv = [a.replace(str(R / 'build/hc-up-panel-normal-r648/captured-link'), str(B / 'captured-link')) for a in argv]
binary = B / 'synapse-lie-bench-captured'
argv[argv.index('-o') + 1] = str(binary)
commands = []
for name, command, cwd in [('link', argv, Path(recipe['cwd'])),
                            ('masked', [str(binary), '--suite', 'core', '--build-info'], R)]:
    with (H / (name + '-capture.log')).open('xb') as output:
        code = subprocess.run(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, timeout=120).returncode
    commands.append(dict(label=name, argv=command, cwd=str(cwd), actual_exit_code=code))
    (H / 'capture-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert code == 0, (name, code)
with binary.open('rb') as stream:
    fatbin = hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
assert fatbin == normal['hip_fatbin_sha256'] and b'LIE_DIAG_HC_UP_PANEL' not in binary.read_bytes()
for record in [normal, selected]:
    for pin in [*record['archives'].values(), *record['binaries'].values()]:
        assert sha(R / pin['path']) == pin['sha256']
out = dict(passed=True, GPU_used=False, model_inference=False,
    capture_only_post_measurement_scope_three=True, no_model_core_or_GPU_rebuild=True,
    candidate=dict(path=str(binary.relative_to(R)), sha256=sha(binary)),
    control=selected['binaries']['captured'], candidate_hip_fatbin_sha256=fatbin,
    control_hip_fatbin_sha256=selected['shared_fatbin_sha256'],
    normal_build_receipt_sha256=sha(E / 'r648-hc-up-panel-normal-preparation/build-receipt.json'),
    capture_wrapper_receipt_sha256=sha(E / 'r646-hc-up-panel-model8k/capture-build-receipt.json'),
    source_sha256=capture['source_sha256'], commands=commands)
(H / 'capture-build-receipt.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, candidate=out['candidate'], GPU_used=False)))
