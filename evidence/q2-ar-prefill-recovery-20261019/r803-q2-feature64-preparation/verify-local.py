# SPDX-License-Identifier: MIT
"""Read-only final CPU preparation verification, not a GPU qualification."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
BASE = 'c8945385e201c4712846248b89fa9cb88e96467e'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    result = json.loads((H / 'preparation.json').read_bytes())
    assert result['passed'] and result['source_sha256'] == sha(H / 'check-local.py')
    assert all(row['actual_exit_code'] == 0 for row in result['commands'])
    assert [row['label'] for row in result['commands']] == [
        'composition-controls', 'actual-composition', 'compile-normal', 'run-normal',
        'compile-sanitized', 'run-sanitized', 'compile-host-fixture', 'inspect-host-fixture']
    for path, want in result['input_sha256'].items():
        assert sha(ROOT / path) == want, path
    module_path = ROOT / 'tools/qualification/q2-feature64-compose.py'
    spec = importlib.util.spec_from_file_location('final_q2_feature64_composer', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    canonical = ROOT / 'kernels/hip/qwen_flash/routed.hpp'
    generated, proof = module.compose(canonical.read_bytes())
    fixture = module.fixture((ROOT / 'tools/qualification/q2-wave-gpu.cpp').read_bytes())
    assert generated == (H / 'q2-feature64-generated.hpp').read_bytes()
    assert fixture == (H / 'q2-feature64-gpu.cpp').read_bytes()
    saved = json.loads((H / 'q2-feature64-generated.composition.json').read_bytes())
    assert all(saved[key] == value for key, value in proof.items())
    assert saved['generated_fixture_sha256'] == hashlib.sha256(fixture).hexdigest()
    oracle = Path('tools/qualification/q2-full-array-proof.hpp')
    old = subprocess.check_output(['git', 'show', BASE + ':' + str(oracle)], cwd=ROOT)
    formatting = json.loads((H / 'oracle-formatting.json').read_bytes())
    assert hashlib.sha256(old).hexdigest() == formatting['old_sha256']
    assert re.sub(rb'\s+', b'', old) == re.sub(rb'\s+', b'', (ROOT / oracle).read_bytes())
    assert sha(H / 'oracle-formatting.json') == result['oracle_formatting_proof_sha256']
    for role, bm, threads in [('native', 128, 256), ('candidate', 64, 128)]:
        row = result['source_full48_live_descriptor_budget'][role]
        lds = bm * 4 * 16 + 4 * 2 * bm * 4 + 2 * 4 * 49 * 16
        assert row['static_LDS_bytes'] == max(8192, lds)
        assert row['feature_CTAs'] == 2560 // bm
        assert row['activation_fetch_slots_per_thread'] == (384 + threads - 1) // threads
        assert row['logical_weight_load_bytes'] == 2560 * 10 * 2 * (32 + 4 + 2)
        assert row['logical_activation_load_bytes'] == (2560 // bm) * 48 * 640 * 2
        assert row['stage_barriers_per_CTA'] == (640 // 64) * 2
    for base in [H.parent / 'r795-q8-generic-cu-operator-preparation', H]:
        manifest = json.loads((base / 'sdk-header-manifest.json').read_bytes())
        for name, pin in manifest['files'].items():
            assert sha(H / 'sdk-headers' / name) == pin['sha256']
            assert sha(base / 'sdk-headers' / name) == pin['sha256']
    assert sha(H / 'fixture-host-only.o') == result['actual_host_fixture_object']['sha256']
    assert result['actual_host_fixture_object']['AMDGPU_images'] == 0
    thermal = json.loads((H / 'local-qualification-final-r2-thermal/result.json').read_bytes())
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0
    assert max(thermal['peak_c'].values()) < 98
    assert not result['actual_HIP_compile_or_link'] and not result['performance_measured']
    out = dict(passed=True, CPU_preparation_only=True, GPU_qualified=False,
        source_sha256=sha(Path(__file__)), preparation_sha256=sha(H / 'preparation.json'),
        composition_sha256=sha(H / 'q2-feature64-generated.composition.json'),
        all_current_sources_and_generated_outputs_match=True, all_source_byte_budgets_recomputed=True,
        original_oracle_base_commit=BASE, original_oracle_nonwhitespace_bytes_exact=True,
        all46_SDK_headers_exact=True, actual_final_commands=8, final_peak_C=max(thermal['peak_c'].values()),
        no_selected_product_change=True, new_GPU_work=False, future_grant=False)
    (H / 'verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
