# SPDX-License-Identifier: MIT
"""Compile real caller expressions; no GPU or CPU model forward is executed.

The leaf recorder deliberately has no numerical implementation. This probes
the actual argument/default boundary which R817 demonstrated was missing;
full model compilation, GPU launch and timing remain separate gates.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
QUAL = Path(__file__).resolve().parent
PARENT = ROOT / ('evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/'
    'lie-q8-cu-normal-build-20261105-r757/workspace/canonical-executor.cpp')
HEADER = PARENT.parent / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp'
ANCHORS = ('Dense(l.indexer_k,', 'Dense(l.indexer_q,',
           'Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens,',
           'MoeShared(l, x, n_tokens, error_msg',
           'MoePrepare(l, x, n_tokens, error_msg',
           'Moe(l, s_.mixed, s_.block_out, n, error_msg')
METHODS = ('Attention', 'Attention', 'MoeShared', 'MoePrepare', 'Moe', 'ForwardBody')


def method_definitions(source, name):
    """Slice actual bool method definitions, ignoring quoted/comment braces."""
    prefix = 'bool Executor::' + name + '('
    definitions = []
    offset = 0
    while (start := source.find(prefix, offset)) != -1:
        opening = source.index('{', start)
        depth, state, escaped = 0, 'code', False
        i = opening
        while i < len(source):
            ch, pair = source[i], source[i:i + 2]
            if state == 'line':
                if ch == '\n': state = 'code'
            elif state == 'comment':
                if pair == '*/': state = 'code'; i += 1
            elif state in ('"', "'"):
                if escaped: escaped = False
                elif ch == '\\': escaped = True
                elif ch == state: state = 'code'
            elif pair == '//': state = 'line'; i += 1
            elif pair == '/*': state = 'comment'; i += 1
            elif ch in ('"', "'"): state = ch
            elif ch == '{': depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    definitions.append(dict(signature=source[start:opening],
                        body=source[opening + 1:i], source=source[start:i + 1]))
                    offset = i + 1
                    break
            i += 1
        else:
            raise ValueError('Unterminated actual method: ' + name)
    if not definitions:
        raise ValueError('Actual method missing: ' + name)
    return definitions


def method(source, name, legacy=False):
    values = method_definitions(source, name)
    selected = [v for v in values if ('bool ordinary_decode' in v['signature']) is not legacy]
    if not selected and not legacy and len(values) == 1:
        selected = values
    if len(selected) != 1:
        raise ValueError('Actual method overload is missing or ambiguous: ' + name)
    return selected[0]


def call(source, anchor):
    if source.count(anchor) != 1:
        raise ValueError('Caller expression is absent or ambiguous: ' + anchor)
    start = source.index(anchor)
    opening = source.index('(', start)
    nesting = 1
    for end in range(opening + 1, len(source)):
        nesting += (source[end] == '(') - (source[end] == ')')
        if not nesting:
            return source[start:end + 1]
    raise ValueError('Unterminated source caller')


def program(calls, legacy=False):
    source = r'''// SPDX-License-Identifier: MIT
// CPU call-expression recorder only; no model arithmetic or GPU substitute.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
struct Layer { int indexer_k{},indexer_q{},shexp_down{}; };
struct Scratch { float *ik{},*iq{},*mixed{},*block_out{},*shexp_up{},*shexp_out{}; };
struct Session { bool mtp_enabled_{}; };
struct Harness {
 Scratch s_{};
 mutable bool observed{};
 bool Dense(int,const float*,float*,std::uint32_t,std::string*,bool value=false)const {observed=value;return true;}
 bool MoeShared(const Layer&,const float*,std::uint32_t,std::string*,bool value=false)const {observed=value;return true;}
 bool MoePrepare(const Layer&,const float*,std::uint32_t,std::string*,bool=false,bool=false,bool=false,bool value=false)const {observed=value;return true;}
 bool Moe(const Layer&,const float*,float*,std::uint32_t,std::string*,bool=false,const int* =nullptr,bool value=false)const {observed=value;return true;}
'''
    for index, expression in enumerate(calls):
        source += ''' bool edge%d(bool ordinary_decode,bool mtp,bool speculative,bool prefill_phase)const {
 [[maybe_unused]] Layer l{};
 [[maybe_unused]] Session session{mtp};
 [[maybe_unused]] const float *x=nullptr;
 [[maybe_unused]] std::string *error_msg=nullptr;
 [[maybe_unused]] std::uint32_t n_tokens=1,n=1;
 [[maybe_unused]] int iq2_scope=0;
 [[maybe_unused]] float *out=nullptr;
 [[maybe_unused]] bool last_only=false,router_ready=false,shared_ready=false,topk_ready=false;
 [[maybe_unused]] bool ordinary_input_decode=ordinary_decode;
 (void)speculative;(void)prefill_phase;
 return %s;
 }
''' % (index, expression)
    if legacy:
        source = source.replace('[[maybe_unused]] int iq2_scope=0;',
                                '[[maybe_unused]] const int *iq2_scope=nullptr;')
    source += '''};
int main() {
 Harness h;unsigned cases=0,wrong=0;
 for(unsigned flags=0;flags<16;++flags) {
  const bool ordinary=(flags&1)!=0,mtp=(flags&2)!=0;
  const bool speculative=(flags&4)!=0,prefill=(flags&8)!=0;
  [[maybe_unused]] const bool admitted=ordinary&&!mtp&&!speculative&&!prefill;
'''
    for index in range(len(calls)):
        argument = 'ordinary' if index == 5 or legacy else 'admitted'
        expected = 'false' if legacy else 'admitted'
        source += ' assert(h.edge%d(%s,mtp,speculative,prefill));++cases;if(h.observed!=%s)++wrong;\n' % (index, argument, expected)
    source += ''' }
 std::printf("{\\"CPU_call_expression_cases\\":%u,\\"missing_or_wrong_forwarded_flags\\":%u}\\n",cases,wrong);
 return wrong==0?0:wrong==6?7:1;
}
'''.replace('\\"', '\\"')
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sanitized', action='store_true')
    args = parser.parse_args()
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('actual_private_composer', QUAL / 'q8-generic-cu-model-compose.py')
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    raw, header = PARENT.read_bytes(), HEADER.read_bytes()
    composed, proof = model.compose(raw)
    composed_header, header_proof = model.compose_header(header)
    assert proof['inverse_exact'] and header_proof['inverse_exact']
    assert header_proof['legacy_helper_declarations_preserved']
    assert all(before in composed_header.decode() for before, _ in model.HEADER_EDITS)
    prior, current = [[call(method(text, name)['body'], anchor)
                       for name, anchor in zip(METHODS, ANCHORS, strict=True)]
                      for text in (raw.decode(), composed.decode())]
    assert all(a != b for a, b in zip(prior, current, strict=True))
    records = []
    flags = ['-std=c++20', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-UNDEBUG']
    if args.sanitized:
        flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
    env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1')
    cases = [('R817-missing-flags', prior, 7, 6, False), ('forwarded', current, 0, 0, False)]
    for guard in ('!session.mtp_enabled_', '!speculative', '!prefill_phase'):
        mutated = list(current)
        assert guard in mutated[-1]
        mutated[-1] = mutated[-1].replace(guard, 'true')
        cases.append(('missing-' + guard[1:].replace('.', '-'), mutated, 1, 1, False))
    legacy_calls = [call(method(composed.decode(), name, legacy=True)['body'], anchor)
                    for name, anchor in [('Moe', 'Moe(l,'), ('MoePrepare', 'MoePrepare(l,'),
                                         ('MoeShared', 'MoeShared(l,')]]
    cases.append(('legacy-default-false', legacy_calls, 0, 0, True))
    for label, expressions, exit_code, wrong, legacy in cases:
        src, exe = out / (label + '.cpp'), out / label
        src.write_text(program(expressions, legacy=legacy))
        command = ['g++', *flags, str(src), '-o', str(exe)]
        compiled = subprocess.run(command, capture_output=True, timeout=40)
        (out / (label + '-compile.log')).write_bytes(compiled.stdout + compiled.stderr)
        if compiled.returncode:
            raise RuntimeError('Actual seam compiler failed: ' + label)
        child = subprocess.run([str(exe)], env=env, capture_output=True, timeout=20)
        (out / (label + '-stdout')).write_bytes(child.stdout)
        (out / (label + '-stderr')).write_bytes(child.stderr)
        value = json.loads(child.stdout)
        assert child.returncode == exit_code, (label, child.returncode, child.stderr)
        assert value['CPU_call_expression_cases'] == len(expressions) * 16 and value['missing_or_wrong_forwarded_flags'] == wrong
        records.append(dict(case=label, compile_argv=command, compiler_exit=compiled.returncode,
                            actual_exit_code=child.returncode, expected_exit_code=exit_code,
                            expected_refusal=exit_code != 0, counters=value))
    result = dict(passed=True, CPU_only=True, model_inference=False, GPU_used=False,
        numerical_leaf_mocked=True, actual_caller_expressions=True, full_model_compilation_verified=False,
        sanitizer=('ASan/UBSan/LSan1' if args.sanitized else 'none'), commands=records,
        original_source_sha256=hashlib.sha256(raw).hexdigest(),
        composed_source_sha256=hashlib.sha256(composed).hexdigest(),
        original_header_sha256=hashlib.sha256(header).hexdigest(),
        composed_header_sha256=hashlib.sha256(composed_header).hexdigest(),
        original_call_expressions=prior, composed_call_expressions=current,
        legacy_wrapper_call_expressions=legacy_calls, legacy_wrapper_cases=48,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__).resolve(), QUAL / 'q8-generic-cu-model-compose.py')},
        model_launch_verified=False, model_performance_measured=False, future_grant=False)
    (out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CPU_only=True, caller_edges=6, cases_per_program=96,
                         actual_programs=len(cases), legacy_cases=48, full_model_compilation_verified=False)))


if __name__ == '__main__':
    main()
