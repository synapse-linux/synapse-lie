# SPDX-License-Identifier: MIT
"""Compile a retained-declaration consumer against actual compatibility wrappers.

Only signatures, wrappers and mock boolean leaves are compiled. No GPU or
CPU model forward, tensor layout or complete model compilation is simulated.
The real executor object must separately preserve every original strong symbol.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
QUAL = Path(__file__).resolve().parent
PARENT = ROOT / ('evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/'
    'lie-q8-cu-normal-build-20261105-r757/workspace/canonical-executor.cpp')
HEADER = PARENT.parent / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp'
NAMES = ('Moe', 'MoePrepare', 'MoeShared')
PREFIX = 'gufo::models::qwen38_flash_next::rocm::Executor::'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def declarations(header, name):
    prefix = '  bool ' + name + '('
    values, start = [], 0
    while (at := header.find(prefix, start)) >= 0:
        end = header.index(';', at) + 1
        values.append(header[at:end])
        start = end
    assert values
    return values


def class_source(decls):
    return ('// SPDX-License-Identifier: MIT\n'
        '// ABI-only mock types; no numerical implementation or layout claim.\n'
        '#include <cstdint>\n#include <string>\n'
        'struct lie_qwen_iq2_prefill_scope {};\n'
        'namespace gufo::models::qwen38_flash_next::rocm {\n'
        'struct DeviceLayer {};\nclass Executor {public:\n' + '\n'.join(decls) + '\n};\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-archive', type=Path, required=True)
    parser.add_argument('--failed-executor', type=Path)
    parser.add_argument('--sanitized', action='store_true')
    args = parser.parse_args()
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = load('actual_composer', QUAL / 'q8-generic-cu-model-compose.py')
    seams = load('actual_method_slices', QUAL / 'check-q8-generic-cu-semantic-seams.py')
    builder = load('actual_executor_ABI', QUAL / 'q8-generic-cu-model-build.py')
    cpp, proof = model.compose(PARENT.read_bytes())
    hpp, hp = model.compose_header(HEADER.read_bytes())
    assert proof['legacy_helper_signatures_preserved'] and hp['legacy_helper_declarations_preserved']
    old = [d for n in NAMES for d in declarations(HEADER.read_text(), n)]
    new = [d for n in NAMES for d in declarations(hpp.decode(), n)]
    assert len(old) == 3 and len(new) == 6 and all(d in new for d in old)
    legacy = [seams.method(cpp.decode(), n, legacy=True)['source'] for n in NAMES]
    leaves = [seams.method(cpp.decode(), n)['signature'] + '{return !ordinary_decode;}' for n in NAMES]
    sources = {
        'retained-consumer.cpp': class_source(old) + '''}
int main() {
 using namespace gufo::models::qwen38_flash_next::rocm;
 Executor e; DeviceLayer l; std::string detail;
 return e.Moe(l,nullptr,nullptr,1,&detail) &&
        e.MoePrepare(l,nullptr,1,&detail) && e.MoeShared(l,nullptr,1,&detail) ? 0 : 1;
}
''',
        'missing-legacy.cpp': class_source([d for d in new if d not in old]) + '\n'.join(leaves) + '\n}\n',
        'compatible.cpp': class_source(new) + '\n'.join(leaves + legacy) + '\n}\n',
    }
    env = dict(os.environ, LC_ALL='C', ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1')
    flags = ['-std=c++20', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter']
    if args.sanitized:
        flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
    commands = []
    def run(label, argv, expected):
        child = subprocess.run([str(x) for x in argv], env=env, capture_output=True, timeout=45)
        (out / (label + '.stdout')).write_bytes(child.stdout)
        (out / (label + '.stderr')).write_bytes(child.stderr)
        commands.append(dict(label=label, argv=[str(x) for x in argv], actual_exit_code=child.returncode, expected_exit_code=expected))
        assert child.returncode == expected, (label, child.returncode, child.stderr)
        return child
    for name, source in sources.items():
        src = out / name
        src.write_text(source)
        run('compile-' + src.stem, ['g++', *flags, '-c', src, '-o', src.with_suffix('.o')], 0)
    failed = run('link-missing-legacy', ['g++', *flags, out / 'retained-consumer.o',
        out / 'missing-legacy.o', '-o', out / 'missing-legacy'], 1)
    assert b'undefined reference' in failed.stderr and all(n.encode() in failed.stderr for n in NAMES)
    run('link-compatible', ['g++', *flags, out / 'retained-consumer.o', out / 'compatible.o', '-o', out / 'consumer'], 0)
    run('run-compatible', [out / 'consumer'], 0)
    original = out / 'original-executor.o'
    original.write_bytes(subprocess.check_output(['/usr/bin/ar', 'p', str(args.original_archive), 'executor.cpp.o']))
    wanted = {n: h for n, h in builder.strong_executor_exports(original).items()
              if any(h.startswith(PREFIX + method + '(') for method in NAMES)}
    assert len(wanted) == 3
    def symbols(path):
        raw = subprocess.check_output(['/usr/bin/nm', '-g', '--defined-only', str(path)], text=True)
        return {parts[-1] for line in raw.splitlines() if len(parts := line.split()) >= 3 and parts[-2] == 'T'}
    # Exact ELF keys: an old mangled name can be the prefix of its new
    # bool-extended overload; substring membership gives a false match.
    definitions = symbols(out / 'compatible.o')
    missing = symbols(out / 'missing-legacy.o')
    assert all(n in definitions for n in wanted) and all(n not in missing for n in wanted)
    refused_real = None
    if args.failed_executor:
        failed_exports = builder.strong_executor_exports(args.failed_executor)
        refused_real = {n: h for n, h in builder.strong_executor_exports(original).items() if n not in failed_exports}
        assert refused_real == wanted
        try:
            builder.check_executor_compatibility(original, args.failed_executor)
        except ValueError as error:
            assert 'Retained executor ABI symbols missing:' in str(error)
        else:
            raise AssertionError('Accepted the actual R819 missing-symbol executor')
    result = dict(passed=True, CPU_only=True, GPU_used=False, model_inference=False,
        numerical_leaves_mocked=True, complete_model_compile_verified=False,
        retained_header_consumer_link_verified=True, original_helper_symbols=wanted,
        missing_legacy_link_refused=True, legacy_wrappers_exact_source=True,
        actual_R819_missing_symbols_refused=refused_real,
        original_archive_sha256=hashlib.sha256(args.original_archive.read_bytes()).hexdigest(),
        original_executor_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        composed_source_sha256=hashlib.sha256(cpp).hexdigest(),
        composed_header_sha256=hashlib.sha256(hpp).hexdigest(),
        sanitized=args.sanitized, commands=commands,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(), QUAL / 'q8-generic-cu-model-compose.py',
             QUAL / 'check-q8-generic-cu-semantic-seams.py', QUAL / 'q8-generic-cu-model-build.py')},
        future_grant=False)
    (out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CPU_only=True, retained_real_symbols=3,
        missing_link_refused=True, compatible_link_exit=0, actual_old_executor_refused=refused_real is not None)))


if __name__ == '__main__':
    main()
