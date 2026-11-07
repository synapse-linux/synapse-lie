# SPDX-License-Identifier: MIT
"""Relink the qualified Mini server with the already committed HTTP error fix."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
c = read(W / 'contract.json')
parent = read(W / 'parent-build-receipt.json')
b = W / 'build'
b.mkdir()
commands = []


def run(name, argv, cwd=W):
    argv = list(map(str, argv))
    with (b / (name + '.stdout')).open('xb') as out, (b / (name + '.stderr')).open('xb') as err:
        p = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, timeout=300)
    commands.append(dict(name=name, argv=argv, cwd=str(cwd), actual_exit_code=p.returncode))
    (b / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert p.returncode == 0, name
    print(json.dumps(dict(name=name, actual_exit_code=0)), flush=True)


for pin in c['retained_link_inputs']:
    assert Path(pin['path']).stat().st_size == pin['bytes'] and sha(pin['path']) == pin['sha256']
for name, pin in c['source_sha256'].items():
    assert sha(W / name) == pin
run('configure-tests', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'host-tests',
                        '-B', b / 'host-tests', '-DCMAKE_BUILD_TYPE=Release'])
run('build-tests', ['/usr/bin/cmake', '--build', b / 'host-tests', '--parallel', '2'])
run('CTest', ['/usr/bin/ctest', '--test-dir', b / 'host-tests', '--output-on-failure',
              '--output-junit', b / 'tests.xml'])
tests = ET.parse(b / 'tests.xml').getroot().findall('.//testcase')
assert len(tests) == 2 and all(x.find(t) is None for x in tests for t in ('failure', 'error', 'skipped'))
run('compile-response', ['/usr/bin/cc', '-std=c17', '-D_POSIX_C_SOURCE=200809L',
    '-D_GNU_SOURCE', '-D_FILE_OFFSET_BITS=64', '-O3', '-DNDEBUG',
    '-Wall', '-Wextra', '-Werror', '-I' + str(W / 'include'), '-I' + str(W / 'src'),
    '-c', W / 'src/http/response.c', '-o', b / 'response.c.o'])
recipe = parent['link_commands']['server']
argv = list(recipe['argv'])
original_response = 'CMakeFiles/synapse-lie-server.dir/src/http/response.c.o'
assert argv.count(original_response) == 1
argv[argv.index(original_response)] = str(b / 'response.c.o')
argv[argv.index('-o') + 1] = str(b / 'synapse-lie-server')
for i, x in enumerate(argv):
    if x.startswith('-Wl,-Map='):
        argv[i] = '-Wl,-Map=' + str(b / 'server-link.map')
    elif x.startswith('-Wl,--dependency-file='):
        argv[i] = '-Wl,--dependency-file=' + str(b / 'server-link.d')
run('link-server', argv, recipe['cwd'])
server = b / 'synapse-lie-server'
run('fatbin', ['/usr/bin/objcopy', '-O', 'binary', '--only-section=.hip_fatbin',
                server, b / 'fatbin.bin'])
assert sha(b / 'fatbin.bin') == parent['shared_fatbin_sha256']
run('old-symbols', ['/usr/bin/nm', '-g', '--defined-only', str(Path(recipe['cwd']) / original_response)])
run('new-symbols', ['/usr/bin/nm', '-g', '--defined-only', b / 'response.c.o'])
symbols = lambda name: Counter(' '.join(line.split()[1:]) for line in
                               (b / name).read_text().splitlines() if line.strip())
assert symbols('old-symbols.stdout') == symbols('new-symbols.stdout')
for flag in ['--build-info', '--help']:
    run('masked-' + flag[2:], [server, flag])
for pin in c['retained_link_inputs']:
    assert sha(pin['path']) == pin['sha256']
record = dict(passed=True, actual_CTests=2, source_fix_commit='525639a189a82d735c78fe74d3bed7e34104a380',
    only_replaced_server_object=original_response, original_model_archives_unchanged=True,
    all39_numerical_images_byte_identical=True, shared_fatbin_sha256=sha(b / 'fatbin.bin'),
    public_response_symbols_unchanged=True, commands=commands, GPU_used=False,
    numerical_compilation=False, model_inference=False, future_grant=False,
    binaries={'server': dict(path='build/synapse-lie-server', sha256=sha(server), bytes=server.stat().st_size)})
(b / 'build-receipt.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record['binaries']), flush=True)
