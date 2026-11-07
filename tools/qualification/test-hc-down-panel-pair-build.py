# SPDX-License-Identifier: MIT
"""Fail-closed source/compile/CTest/replay fixtures, never a real HIP build."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_panel_build', HERE/'hc-down-panel-pair-build.py')
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def run(reference):
    rejected = []

    def reject(label, call):
        try:
            call()
        except (ValueError, KeyError, TypeError, ET.ParseError, OSError):
            rejected.append(label)
        else:
            raise AssertionError('Invalid HC build evidence accepted: '+label)

    with tempfile.TemporaryDirectory(prefix='lie-hc-panel-build-test-') as temporary:
        root = Path(temporary)
        private = root/'build/private'
        private.mkdir(parents=True)
        path = private/'compile_commands.json'
        units = []
        for mode in ['normal','sanitized']:
            for kind in ['entry','graph']:
                for name in ['qwen_hc.c','qwen_hc_state.c','qwen_token_ops.c',
                             'test-hc-down-panel-pair-entry.cpp' if kind == 'entry'
                             else 'test-hc-down-panel-pair.c']:
                    source = (root/'src/models'/name if name.startswith('qwen_') else
                              private/name if name.endswith('.cpp') else root/'tools/qualification'/name)
                    flags = ['gcc','-std=c17' if name.endswith('.c') else '-std=c++20','-UNDEBUG']
                    if mode == 'sanitized':
                        flags += ['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
                    flags += ['-o',str(private/f'CMakeFiles/hc-down-panel-pair-{kind}-{mode}.dir'/(name+'.o'))]
                    units.append(dict(file=str(source), arguments=flags))
        units.append(dict(file=str(root/'tools/qualification/hc-down-panel-pair-probe.hip'),
            arguments=['clang++','-std=c++20','-O3','--offload-arch=gfx1151','-ffast-math',
                       '-fno-finite-math-only','-o',str(private/'CMakeFiles/hc_down_panel_pair.dir/probe.o')]))

        def compile_check(rows):
            path.write_text(json.dumps(rows))
            return build.commands(path)

        assert len(compile_check(units)) == 17
        reject('missing-unit', lambda: compile_check(units[:-1]))
        reject('extra-unit', lambda: compile_check(units+[units[-1]]))
        for i, row in enumerate(units):
            for flag in ['-std=c17' if row['file'].endswith('.c') else '-std=c++20',
                         '-ffast-math' if i == 16 else '-UNDEBUG']:
                bad = copy.deepcopy(units)
                bad[i]['arguments'].remove(flag)
                reject(f'unit{i}-missing-{flag}', lambda: compile_check(bad))
            bad = copy.deepcopy(units)
            bad[i]['file'] = str(root/'foreign'/Path(row['file']).name)
            reject(f'unit{i}-same-basename-wrong-path', lambda: compile_check(bad))
        for flag in ['--offload-arch=gfx1151','-fno-finite-math-only','-O3']:
            bad = copy.deepcopy(units)
            bad[-1]['arguments'].remove(flag)
            reject('HIP-missing-'+flag, lambda: compile_check(bad))
        for name, value in [('CU-mode','-mcumode'), ('wrong-target','--offload-arch=gfx1100')]:
            bad = copy.deepcopy(units)
            if name == 'wrong-target': bad[-1]['arguments'].remove('--offload-arch=gfx1151')
            bad[-1]['arguments'].append(value)
            reject(name, lambda: compile_check(bad))
        for index in [8,9,10,11,12,13,14,15]:
            for flag in ['-fsanitize=address,undefined','-fno-pie','-fno-omit-frame-pointer']:
                bad = copy.deepcopy(units)
                bad[index]['arguments'].remove(flag)
                reject(f'sanitizer-{index}-{flag}', lambda: compile_check(bad))
        xml = root/'tests.xml'

        def ctest_check(names, tag=None, status='run'):
            suite = ET.Element('testsuite')
            for name in names:
                case = ET.SubElement(suite, 'testcase', name=name, status=status)
                if tag is not None: ET.SubElement(case, tag)
            ET.ElementTree(suite).write(xml)
            return build.tests(xml)

        names = sorted(build.TESTS)
        assert ctest_check(names) == 6
        reject('missing-CTest', lambda: ctest_check(names[:-1]))
        reject('extra-CTest', lambda: ctest_check(names+['foreign']))
        reject('duplicate-CTest', lambda: ctest_check(names[:-1]+names[:1]))
        for tag in ['failure','error','skipped']:
            reject('CTest-'+tag, lambda: ctest_check(names, tag=tag))
        reject('CTest-not-run', lambda: ctest_check(names, status='notrun'))

        (root/'inputs').mkdir()
        native = root/'inputs/native.hsaco'
        shutil.copyfile(reference, native)
        manifest = {'inputs/native.hsaco': dict(bytes=native.stat().st_size, sha256=build.sha(native))}
        contract = dict(schema='lie.hc-down-panel-pair-build-input.v1',
                        native_image_sha256=build.NATIVE_IMAGE_SHA256,
                        native_function_sha256=build.NATIVE_FUNCTION_SHA256)

        def input_check(values, cfg):
            (root/'source-inputs.json').write_text(json.dumps(values))
            (root/'input-contract.json').write_text(json.dumps(cfg))
            return build.inputs(root)

        assert input_check(manifest, contract) == contract
        reject('empty-inputs', lambda: input_check({}, contract))
        for key, value in [('bytes', -1), ('bytes', True), ('sha256', '0'*64), ('sha256', 'G'*64)]:
            bad = copy.deepcopy(manifest)
            bad['inputs/native.hsaco'][key] = value
            reject('input-'+key+'-'+str(value), lambda: input_check(bad, contract))
        for name in ['../native.hsaco','/tmp/native.hsaco']:
            bad = {name:manifest['inputs/native.hsaco']}
            reject('input-path-'+name, lambda: input_check(bad, contract))
        for key in ['schema','native_image_sha256','native_function_sha256']:
            bad = dict(contract)
            bad[key] = 'wrong'
            reject('control-identity-'+key, lambda: input_check(manifest, bad))

        fake = dict(passed=True, resources={
            name:dict(disassembly_sha256='a'*64, ISA=dict(code_sha256='b'*64),
                      descriptor_hex='00'*64) for name in ['parent','candidate']})
        different_paths = copy.deepcopy(fake)
        for role in ['parent','candidate']: different_paths['resources'][role]['disassembly_sha256'] = 'c'*64
        assert build.audit_signature(fake) == build.audit_signature(different_paths)
        for role in ['parent','candidate']:
            bad = copy.deepcopy(fake)
            bad['resources'][role]['ISA']['code_sha256'] = 'd'*64
            assert build.audit_signature(fake) != build.audit_signature(bad)
            bad = copy.deepcopy(fake)
            bad['resources'][role]['descriptor_hex'] = '11'*64
            assert build.audit_signature(fake) != build.audit_signature(bad)
    return dict(passed=True, CPU_only=True, GPU_used=False, HIP_compiled=False,
        compile_commands_and_CTest_XML_are_CPU_fixtures=True,
        negative_controls=rejected, negative_control_count=len(rejected),
        actual_reference_image_sha256=build.sha(reference),
        static_replay_discards_only_two_raw_text_hashes=True, future_grant=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.reference)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=True, GPU_used=False,
                         negative_control_count=result['negative_control_count'])))
