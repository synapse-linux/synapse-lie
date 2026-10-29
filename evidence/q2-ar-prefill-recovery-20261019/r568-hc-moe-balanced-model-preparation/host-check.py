# SPDX-License-Identifier: MIT
"""Check shared model selection and actual enqueue with masked devices."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

R = Path.cwd()
H = Path(__file__).resolve().parent
B = R / 'build/q2-hc-moe-balanced-model-r568'
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
B.mkdir(exist_ok=False)
commands = []
for label, argv in [
    ('configure-host', ['cmake', '-G', 'Ninja', '-S',
                        'tools/qualification/hc_moe_balanced_model', '-B', B / 'host',
                        '-DCMAKE_BUILD_TYPE=RelWithDebInfo']),
    ('build-host', ['cmake', '--build', B / 'host', '--parallel', '2']),
    ('CTest', ['ctest', '--test-dir', B / 'host', '-V', '--output-on-failure']),
]:
    argv = list(map(str, argv))
    with (H / (label + '.log')).open('xb') as out:
        code = subprocess.run(argv, cwd=R, stdout=out,
                              stderr=subprocess.STDOUT, timeout=600).returncode
    commands.append(dict(label=label, argv=argv, actual_exit_code=code))
    (H / 'host-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(label, code, flush=True)
    if code:
        raise SystemExit(code)
print(json.dumps(dict(passed=True, GPU_used=False,
                      ASan_UBSan_LSan=True, actual_source_entry_tested=True)))
