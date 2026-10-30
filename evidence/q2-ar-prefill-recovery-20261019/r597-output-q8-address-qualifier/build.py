# SPDX-License-Identifier: MIT
"""Link, never recompile, the exact R596 numerical object into GPU qualifiers."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/q2-output-q8-address-qualifier-r597'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    receipt = json.loads((R / 'docs/development/validation/qwen-output-q8-address-preparation-2026-10-30.json').read_text())
    assert receipt['passed'] and not receipt['GPU_used'] and receipt['original_native_matched_function_bytes_exact']
    numerical = receipt['objects']['candidate']
    assert sha(R / numerical['path']) == numerical['sha256']
    native, buffer = (receipt['arms'][name]['symbol'] for name in ('matched-native64', 'buffer32'))
    configure = ['cmake', '-G', 'Ninja', '-S', str(R / 'tools/qualification/output_q8_address_component'), '-B', str(B),
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DPython3_EXECUTABLE=' + sys.executable,
        '-DLIE_OUTPUT_NUMERICAL_OBJECT=' + str(R / numerical['path']), '-DLIE_OUTPUT_NUMERICAL_SHA256=' + numerical['sha256'],
        '-DLIE_OUTPUT_NATIVE_SYMBOL=' + native, '-DLIE_OUTPUT_BUFFER_SYMBOL=' + buffer]
    commands = []
    for label, argv in [('configure', configure), ('build', ['cmake', '--build', str(B), '--parallel', '2'])]:
        with (H / (label + '.log')).open('xb') as stream:
            code = subprocess.run(argv, cwd=R, stdout=stream, stderr=subprocess.STDOUT, timeout=600).returncode
        commands.append(dict(label=label, argv=argv, actual_exit_code=code))
        (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        print(label, code, flush=True)
        if code:
            raise SystemExit(code)
    fixtures = {}
    for role, name in [('raw', 'lie-output-q8-transport'), ('numerical', 'lie-output-q8-qualify')]:
        path = B / name
        result = subprocess.run([str(path), '--build-info'], capture_output=True, timeout=20)
        (H / (role + '-masked-preflight.log')).write_bytes(result.stdout)
        assert result.returncode == 0
        info = json.loads(result.stdout)
        assert info['target'] == 'gfx1151' and not info['model_inference'] and not info['performance_assessed']
        fixtures[role] = dict(path=str(path.relative_to(R)), sha256=sha(path), build_info=info)
    recipes = json.loads((B / 'compile_commands.json').read_text())
    assert not any(row['file'].endswith(('/f16_projection_body.inc', '/output-q8-address-probe.hip', '/attention_fixed_surface.hip')) for row in recipes)
    (H / 'compile-commands.json').write_text(json.dumps(recipes, indent=2) + '\n')
    out = dict(passed=True, GPU_used=False, numerical_object_recompiled=False, numerical_object=numerical,
        fixtures=fixtures, numerical_symbols=dict(parent=native, candidate=buffer), commands=commands,
        actual_GPU_numerics_qualified=False, performance_assessed=False, future_grant=False)
    (H / 'build-result.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, GPU_used=False, fixtures={k: v['sha256'] for k, v in fixtures.items()})))


if __name__ == '__main__':
    main()
