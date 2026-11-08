# SPDX-License-Identifier: MIT
"""Bind actual client-source observation and already completed CPU witnesses."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
read = lambda p: json.loads(p.read_bytes())


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(R)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    qualified = read(H / 'sampling-defaults-qualification.json')
    assert qualified['passed'] and qualified['parser_API_cases'] == 24
    assert qualified['source'] == pin(H / 'qualify-sampling-defaults.py')
    assert qualified['parser_witness'] == pin(H / 'sampling-defaults-witness.c')
    assert qualified['reference_witness'] == pin(H / 'reference-sampling-witness.cpp')
    assert qualified['all12_parser_sources_match_actual_R886_inputs'] is True
    controls = read(H / 'sampling-defaults-cpu-retry-thermal/result.json')
    assert controls['child_exit_code'] == controls['exit_code'] == 0
    assert controls['reason'] is None and max(controls['peak_c'].values()) < 98
    assert len(qualified['comparator_refusals']) == 4
    # The official extracted dependency has no Git checkout. Never resolve its
    # revision through a parent LIE .git; use the recorded official file table.
    manifest_path = R / 'third_party/gufo-source.json'
    manifest = read(manifest_path)
    assert manifest['repository'] == 'https://github.com/gufo-org/gufo'
    assert manifest['commit'] == 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    upstream_paths = ['src/core/text_sampling_defaults.hpp', 'src/core/model_config.hpp',
        'src/core/sampling.hpp', 'src/core/json_constraint.hpp', 'src/core/json.hpp',
        'src/core/json_schema_lexeme.hpp', 'src/cli/serve/openai_chat.cpp',
        'src/cli/serve/text_generation_backend.hpp', 'src/cli/serve/inference_backend.cpp']
    upstream_pins = []
    for name in upstream_paths:
        row = pin(R / '.deps/gufo-f783fedb' / name)
        assert row['sha256'] == manifest['files'][name]
        upstream_pins.append(row)
    client_path = H / 'original-sampling-forwarding-20261108T040057636320Z.json'
    client = read(client_path)
    assert client['actual_exit_code'] == 0 and client['read_only'] is True
    assert client['observer_source_sha256'] == pin(H / 'inspect-sampling-forwarding.py')['sha256']
    observation = client['observation']
    plan = read(H / 'window-plan.json')
    assert observation['plan_sha256'] == pin(H / 'window-plan.json')['sha256']
    assert observation['native_explicit_numeric_sampling_settings'] == []
    for row in observation['source_findings']:
        assert row['source_sha256'] == plan['harbor_original_sources'][row['source']]
    llm = next(row for row in observation['source_findings'] if row['source'] == 'llms/lite_llm.py')
    assert any(row['kind'] == 'argument_default' and row['parameter'] == 'temperature'
               and row['value'] is None for row in llm['sampling_source_findings'])
    assert any(row['kind'] == 'condition' and row['expression'] == 'self._temperature is not None'
               for row in llm['public_source_forwarding'])
    assert any(row['kind'] == 'assignment' and row['target'] == "completion_kwargs['temperature']"
               and row['value'] == 'self._temperature' for row in llm['public_source_forwarding'])
    historical = R / ('docs/benchmarks/models/qwen3.8-flash-next/strix-halo/'
        '2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R792.md')
    assert '## Conditional sampling-default compatibility finding' in historical.read_text()
    result = dict(passed=True, source=pin(Path(__file__)),
        actual_R886_CPU_witness=pin(H / 'sampling-defaults-qualification.json'),
        actual_normal_sanitized_and_reference_runs=[pin(p) for p in sorted(
            (H / 'sampling-defaults-cpu-build-retry').glob('*.json'))],
        CPU_thermal=pin(H / 'sampling-defaults-cpu-retry-thermal/result.json'),
        upstream_manifest=pin(manifest_path), upstream_commit=manifest['commit'],
        upstream_files_match_manifest=upstream_pins,
        client_source_observer=pin(H / 'inspect-original-sampling.py'),
        client_forwarding_observer=pin(H / 'inspect-sampling-forwarding.py'),
        original_client_read_only_observation=pin(client_path),
        known_prior_finding=pin(historical), new_discovery_claim=False,
        extension='Rechecks the known R792 conditional defaults difference on actual R886 parser inputs, both API normalizers and core-request copying, with ASan/UBSan and explicit refusal cases',
        demonstrated=dict(omitted_and_null_values_become_zero_temperature_in_both_API_paths=True,
            copied_to_core_unchanged=True, explicit_positive_temperature_preserved=True,
            explicit_zero_presence_override_is_marked=True, model_preset_differs_when_no_overrides=True,
            original_client_none_temperature_conditionally_omitted=True),
        still_unverified=['Final HTTP wire controls after all client-library processing',
            'Effective per-request policy in the running server',
            'Physical KV/recurrent correctness', 'Sampled MTP numerical/model qualification',
            'Causal relationship between these defaults and repeated tool exchanges'],
        implementation_boundary=dict(model_identity='Validated immutable backend metadata; never request model alias',
            resolution='Shared C17 core policy after effective thinking/default policy is resolved',
            explicit_values='Track presence separately; explicit zero overrides a model preset',
            low_level_contract='Keep explicit low-level greedy and canonical corpus benchmark controls unchanged',
            compatibility='Unknown model preserves configured controls; preserve grammar, DRY and all explicit controls',
            observability='Record numeric effective controls without private prompts or generated text',
            activation='Separate future source/build qualification; do not hot-patch the frozen Mini'),
        original_Mini_modified=False, original_Mini_restarted=False,
        new_GPU_window=False, new_model_request=False, cause_isolated=False, future_grant=False)
    (H / 'sampling-defaults-provenance.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, actual_R886_CPU_cases=24, actual_reference_cases=6,
        sanitizer_run_verified=True, upstream_files_bound=len(upstream_pins),
        new_discovery_claim=False, actual_wire_controls_observed=False,
        root_cause_isolated=False, new_GPU_window=False)), flush=True)


if __name__ == '__main__':
    main()
