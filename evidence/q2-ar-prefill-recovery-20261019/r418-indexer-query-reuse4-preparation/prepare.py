# SPDX-License-Identifier: MIT
"""Derive private reuse-width arms from one frozen scorer; GPU-masked only."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/q2-indexer-query-reuse4-r418'
PARENT = R / 'build/q2-indexer-carry-normal-r406'
SKILL = Path('/home/paperboy/.codex/skills/kernel-specialization')
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def pinned_runtime():
    plan = read(H.parent / 'r416-hc-moe-rounded-sums-model256k/window-plan.json')
    pins = {}
    for key in ('source_sha256', 'current_source_sha256', 'scope_source_sha256'):
        for name, digest in plan.get(key, {}).items():
            assert sha(R / name) == digest, name
            pins[name] = digest
    return pins


def generate(source):
    # Reuse the complete existing arithmetic and original mark launch. Only
    # query ownership, the unroll count and the corresponding grid can change.
    substitutions = [
        ('const unsigned base=blockIdx.x*2;',
         'const unsigned base=blockIdx.x*LIE_INDEXER_QUERY_REUSE;'),
        ('const unsigned last=min(base+1,n-1);',
         'const unsigned last=min(base+LIE_INDEXER_QUERY_REUSE-1,n-1);'),
        ('#pragma unroll 2', '#pragma unroll LIE_INDEXER_QUERY_REUSE'),
        ('for(unsigned which=0;which<2;++which)',
         'for(unsigned which=0;which<LIE_INDEXER_QUERY_REUSE;++which)'),
        ('dim3(p.score.x,p.score.y)',
         'dim3((b->rows+LIE_INDEXER_QUERY_REUSE-1)/LIE_INDEXER_QUERY_REUSE,p.score.y)'),
    ]
    text = source
    for before, after in substitutions:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    restored = text
    for before, after in reversed(substitutions):
        assert restored.count(after) == 1
        restored = restored.replace(after, before)
    assert restored == source
    prefix = ('// Private generated qualification body; the original source is unchanged.\n'
              '#if LIE_INDEXER_QUERY_REUSE != 2 && LIE_INDEXER_QUERY_REUSE != 4\n'
              '#error "Only the two frozen query ownership widths are supported"\n'
              '#endif\n')
    return prefix + text, substitutions


def main():
    assert all(os.environ.get(name) == '-1' for name in
               ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    assert not B.exists(), 'Exclusive private build; retain any failed attempt'
    pins = pinned_runtime()
    parent_receipt_path = H.parent / 'r406-indexer-carry-normal-preparation/build-receipt.json'
    parent_receipt = read(parent_receipt_path)
    assert parent_receipt['passed']
    body_path = R / 'kernels/hip/qwen_flash/indexer_query_pair.hip'
    assert sha(body_path) == parent_receipt['source_sha256'][str(body_path.relative_to(R))]
    B.mkdir()
    commands = []

    def run(label, argv, timeout=180):
        argv = list(map(str, argv))
        with (H / (label + '.log')).open('xb') as log:
            code = subprocess.run(argv, cwd=R, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
        commands.append(dict(label=label, argv=argv, actual_exit_code=code))
        save(H / 'commands.json', commands)
        assert code == 0, (label, code)

    sources = {}
    for member in ('indexer.hip.o', 'indexer_float_carry.hip.o'):
        path = B / ('parent-' + member)
        with path.open('xb') as stream:
            subprocess.run(['ar', 'p', str(PARENT / 'libgufo_qwen38_flash_next.a'), member],
                           stdout=stream, check=True)
        digest = parent_receipt['archive_members'][member]['candidate_sha256']
        assert sha(path) == digest
        sources[str(path.relative_to(R))] = digest
    body, substitutions = generate(body_path.read_text())
    (B / 'query-reuse-body.hip').write_text(body)
    argv_rows = [shlex.split(line) for line in subprocess.check_output(
        ['ninja', '-C', str(PARENT / 'provider-build'), '-t', 'commands'], text=True).splitlines()]
    recipe = [a for a in argv_rows if '-c' in a and a[a.index('-c') + 1].endswith('/indexer_float_carry.hip')]
    assert len(recipe) == 1
    recipe = recipe[0]
    # Dependency files must remain inside the new private build.
    for width in (2, 4):
        entry = 'lie_hip_qwen_indexer_float_carry' + ('' if width == 2 else '4')
        symbol = 'IndexerQueryFloatCarry' + ('' if width == 2 else '4') + 'Score'
        wrapper = B / f'reuse{width}.hip'
        wrapper.write_text('// SPDX-License-Identifier: MIT\n'
            f'#define LIE_INDEXER_QUERY_REUSE {width}\n'
            '#define LIE_INDEXER_FLOAT_CARRY 1\n'
            f'#define lie_hip_qwen_indexer_pair {entry}\n'
            f'#define IndexerQueryPairScore {symbol}\n'
            '#include "query-reuse-body.hip"\n')
        argv = list(recipe)
        argv[argv.index('-c') + 1] = str(wrapper)
        argv[argv.index('-o') + 1] = str(B / f'reuse{width}.hip.o')
        argv[argv.index('-MF') + 1] = str(B / f'reuse{width}.hip.o.d')
        argv[argv.index('-MT') + 1] = str(B / f'reuse{width}.hip.o')
        run('compile-reuse' + str(width), argv)
    spec = importlib.util.spec_from_file_location('reuse_isa', SKILL / 'scripts/isa_audit.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    arms = {}
    for role, obj, needle in (
            ('selected_pair', B / 'parent-indexer_float_carry.hip.o', 'IndexerQueryFloatCarryScore'),
            ('rebuilt_pair', B / 'reuse2.hip.o', 'IndexerQueryFloatCarryScore'),
            ('reuse_four', B / 'reuse4.hip.o', 'IndexerQueryFloatCarry4Score'),
            ('native', B / 'parent-indexer.hip.o', 'SelectScoreKernel')):
        images = extract_codeobjects(obj, B / ('images-' + role))
        rows = [(image, row) for image in images for row in audit.metadata([image])
                if needle in row['.name']]
        assert len(rows) == 1, role
        image, row = rows[0]
        assert row['.vgpr_count'] > 0 and row['.max_flat_workgroup_size'] >= 256
        assert row['.wavefront_size'] == 32 and row['.group_segment_fixed_size'] <= 65536
        symbol = row['.name']
        run('disassemble-' + role, ['/opt/rocm/lib/llvm/bin/llvm-objdump', '-d',
            '--disassemble-symbols=' + symbol, image])
        inventory = count_function(image, symbol, (H / ('disassemble-' + role + '.log')).read_text())
        assert inventory['instruction_packets'] > 0
        assert any(name.startswith('v_fma') for name in inventory['instructions'])
        arms[role] = dict(object=str(obj.relative_to(R)), object_sha256=sha(obj),
            codeobject=str(image.relative_to(R)), codeobject_sha256=sha(image),
            resources=row, ISA=inventory)
    old, new = [arms[key] for key in ('selected_pair', 'rebuilt_pair')]
    assert old['ISA']['code_sha256'] == new['ISA']['code_sha256'], 'Generality-matched pair changed device code'
    assert old['resources'] == new['resources'], 'Pair ABI/resources changed'
    # All changed ownership widths retain the exact arithmetic body and native
    # mark symbol. GPU numerical equivalence has not yet been tested.
    assert pins == pinned_runtime()
    for path in (body_path, B / 'query-reuse-body.hip', B / 'reuse2.hip', B / 'reuse4.hip',
                 Path(__file__), parent_receipt_path,
                 R / 'tools/qualification/hip_codeobjects.py',
                 R / 'tools/qualification/amdgpu_function_isa.py'):
        sources[str(path.relative_to(R))] = sha(path)
    result = dict(passed=True, axis='1: reuse per byte loaded; query ownership2 to4',
        stage_attribution='docs/development/validation/qwen-selected-context-costs-2026-10-26.json',
        attribution_sha256=sha(R / 'docs/development/validation/qwen-selected-context-costs-2026-10-26.json'),
        GPU_used=False, numerical_GPU_qualified=False, performance_assessed=False,
        production_source_changed=False, normal_default_changed=False,
        generic_pair_device_bytes_and_metadata_exact=True, source_substitutions=substitutions,
        source_sha256=sources, arms=arms, R416_source_pins_preserved=len(pins),
        remaining=['Full score/mask/tie/tail/empty/changed-input GPU qualification',
                   'Complete score+mark timings with native and selected-pair controls',
                   'Matched current-model eligibility and throughput before selection'])
    save(H / 'build-receipt.json', result)
    print(json.dumps(dict(passed=True, pair_device_exact=True,
        resources={key:{n:row['resources'][n] for n in ('.vgpr_count', '.sgpr_count',
            '.private_segment_fixed_size', '.group_segment_fixed_size')} for key,row in arms.items()},
        GPU_used=False, R416_source_pins_preserved=len(pins))))


if __name__ == '__main__':
    main()
