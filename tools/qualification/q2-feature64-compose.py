# SPDX-License-Identifier: MIT
"""Private four-wave feature ownership; reversible original numerical body."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

BEGIN = '__launch_bounds__(256) __global__ void RoutedQ2HalfStorageKernel('
END = '// Experimental activation representation; original encoded weights stay intact.'
OLD_FETCH = '''  constexpr int kActFetch = BK == 2 ? (BN <= 64 ? 2 : 4)
                                    : (BN * BK * 4 + 255) / 256;'''
EDITS = [
    (BEGIN, '__launch_bounds__(128) __global__ void RoutedQ2Feature64Kernel('),
    ('  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");',
     '''  constexpr int kThreads = 128;
  static_assert(BM == 64 && BN == 48 && BK == 2 &&
                kType == WeightType::kQ2_K && kScaled && !kPair && !kPacked &&
                !kWmmaBanks && !kPairedCodeLoad && !kLiveActStores &&
                !kTemporalCodeReuse, "one private four-wave feature axis");'''),
    ('  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave',
     '  constexpr int kWaveRowTiles = 1;  // one original 16-row tile per wave'),
    (OLD_FETCH, '  constexpr int kActFetch = (BN * BK * 4 + kThreads - 1) / kThreads;'),
    ('  static_assert(kActChunks <= kActFetch * 256);',
     '  static_assert(kActChunks <= kActFetch * kThreads);'),
    ('    const int chunk = tid + (i * 256);',
     '    const int chunk = tid + (i * kThreads);'),
    ('const int flat = (unit * 256 + tid) * 2;',
     'const int flat = (unit * kThreads + tid) * 2;'),
    ('int round = 0; round < 16 * BM / (256 * 2);',
     'int round = 0; round < 16 * BM / (kThreads * 2);'),
    ('const unsigned flat = (round * 256 + tid) * 2;',
     'const unsigned flat = (round * kThreads + tid) * 2;'),
]


def compose(raw):
    text = raw.decode()
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError('Canonical Q2 body boundary changed')
    start = text.index(BEGIN)
    end = text.index(END, start)
    old = new = text[start:end]
    for before, after in EDITS:
        if new.count(before) != 1 or after in new:
            raise ValueError('Canonical Q2 feature ownership changed: ' + before)
        new = new.replace(before, after, 1)
    reversed_text = new
    for before, after in reversed(EDITS):
        reversed_text = reversed_text.replace(after, before, 1)
    assert reversed_text == old
    result = (text[:start] + new + text[end:]).encode()
    return result, dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        generated_sha256=hashlib.sha256(result).hexdigest(), reverse_exact=True,
        original_numeric_expressions_preserved=True, feature_rows=64, threads=128,
        wave_size=32, token_rows=48, K_blocks_per_stage=2, activation_fetch_slots=3,
        static_LDS_source_bytes=12416, actual_HIP_compilation=False,
        device_numerics_or_timing=False, production_default_changed=False)


def fixture(raw):
    path = Path(__file__).with_name('q2-code-address-compose.py')
    spec = importlib.util.spec_from_file_location('existing_complete_q2_fixture', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    text = helper.compose(raw.decode(), 'global32')
    for before, after in [
        ('#include "lie/hip_qwen_q2_code_address.h"', '#include "q2-feature64-probe.h"'),
        ('LIE_Q2_CANDIDATE_CODE_ADDRESS', 'LIE_Q2_CANDIDATE_FEATURE64'),
        ('RoutedQ2CodeGlobal32Kernel', 'RoutedQ2Feature64Kernel'),
        ('lie_hip_qwen_routed_q2_code_global32', 'lie_qualify_q2_feature64'),
        ('q2-code-global32', 'q2-feature64'),
    ]:
        assert before in text
        text = text.replace(before, after)
    # Identify the function first. Each arm must then match its own complete
    # authoritative plan; do not weaken the original geometry check.
    check = '      need(param.func&&param.gridDim.x==expected.grid.x&&param.gridDim.y==expected.grid.y&&param.gridDim.z==expected.grid.z&&param.blockDim.x==expected.grid.threads&&param.blockDim.y==1&&param.blockDim.z==1&&param.sharedMemBytes==0,"Captured kernel geometry differs");'
    anchor = '      need(arm<2&&bound[arm]++==0,"Wrong or duplicate captured numerical entry");functions[arm]=param.func;'
    assert text.count(check) == text.count(anchor) == 1
    text = text.replace(check, '      need(param.func,"Captured kernel function missing");', 1)
    replacement = '''      auto arm_plan = expected;
      if (arm) need(lie_q2_feature64_plan_make(&candidate,&bb,&arm_plan),"Private captured plan refused");
''' + check.replace('expected.', 'arm_plan.')
    text = text.replace(anchor, anchor + '\n' + replacement, 1)
    return text.encode()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--canonical', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fixture', type=Path)
    p.add_argument('--fixture-output', type=Path)
    args = p.parse_args()
    if bool(args.fixture) != bool(args.fixture_output):
        p.error('Both fixture paths are required')
    out, proof = compose(args.canonical.read_bytes())
    args.output.write_bytes(out)
    if args.fixture:
        output = fixture(args.fixture.read_bytes())
        args.fixture_output.write_bytes(output)
        proof['fixture_sha256'] = hashlib.sha256(args.fixture.read_bytes()).hexdigest()
        proof['generated_fixture_sha256'] = hashlib.sha256(output).hexdigest()
    args.output.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
