# SPDX-License-Identifier: MIT
"""Exercise notice staging and refusal with no compiler, GPU or system install."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('--cmake', default='cmake')
p.add_argument('--mdns-license', type=Path)
p.add_argument('--gufo-source', type=Path)
args = p.parse_args()
source = args.source.resolve(strict=True)
cases = []
with tempfile.TemporaryDirectory(prefix='lie-agent-notices-') as temporary:
    root = Path(temporary)
    project = root/'project'
    project.mkdir()
    (project/'CMakeLists.txt').write_text(
        '# SPDX-License-Identifier: MIT\ncmake_minimum_required(VERSION 3.20)\n'
        'project(notice_probe NONE)\nfind_package(PkgConfig REQUIRED)\n'
        'if(PROBE_HIDE_SDK_NOTICE)\n'
        'function(pkg_get_variable output package variable)\n'
        'set(${output} "${CMAKE_CURRENT_BINARY_DIR}/missing-sdk" PARENT_SCOPE)\n'
        'endfunction()\nendif()\n'
        'set(PROJECT_SOURCE_DIR "${NOTICE_SOURCE}")\n'
        'set(lie_agent_docs share/doc/lie-agent)\n'
        'if(PROBE_CORE)\nadd_library(lie_runtime INTERFACE)\nset(LIE_AGENT_BACKEND NATIVE)\nendif()\n'
        'include("${NOTICE_SOURCE}/cmake/agent-notices.cmake")\n')

    def configure(label, *options, expected=0):
        build = root/label
        command = [args.cmake, '-S', str(project), '-B', str(build),
                   '-DNOTICE_SOURCE='+str(source), *options]
        result = subprocess.run(command, capture_output=True, text=True, timeout=40)
        assert (result.returncode == 0) == (expected == 0), (label, result.stdout, result.stderr)
        cases.append({'case': label, 'configure_exit_code': result.returncode})
        return build, ' '.join((result.stdout+result.stderr).split())

    def install(label, build, expected=0):
        stage = root/(label+'-stage')
        result = subprocess.run([args.cmake, '--install', str(build), '--prefix', str(stage),
                                 '--component', 'lie-agent-base'],
                                capture_output=True, text=True, timeout=40)
        assert (result.returncode == 0) == (expected == 0), (label, result.stdout, result.stderr)
        cases[-1]['install_exit_code'] = result.returncode
        return stage, ' '.join((result.stdout+result.stderr).split())

    def inventory(stage):
        docs = stage/'share/doc/lie-agent'
        value = json.loads((docs/'licenses/notice-index.json').read_text())
        assert value['schema'] == 1
        paths = set()
        for entry in value['entries']:
            path = Path(entry['path'])
            assert not path.is_absolute() and '..' not in path.parts and path.parts[0] == 'licenses'
            assert entry['path'] not in paths
            paths.add(entry['path'])
            data = (docs/path).read_bytes()
            assert len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256']
        assert not any(f.suffix in ('.c', '.h', '.cpp', '.hpp', '.so', '.a') for f in stage.rglob('*'))
        return paths

    build, _ = configure('standalone')
    stage, _ = install('standalone', build)
    assert inventory(stage) == {'licenses/Ryu-BSL-1.0.txt', 'licenses/ryu-source.json'}
    build, _ = configure('core', '-DPROBE_CORE=ON')
    stage, _ = install('core', build)
    paths = inventory(stage)
    assert {'licenses/core-sources/libuv/LICENSE', 'licenses/core-sources/libuv/LICENSE-extra',
            'licenses/core-sources/libuv-source.json'} <= paths
    wrong = root/'wrong-license'
    wrong.write_text('Owned invalid notice fixture.\n')
    _, error = configure('wrong-sdk', '-DLIE_AGENT_MDNS=ON',
                         '-DLIE_AGENT_MDNS_LICENSE='+str(wrong), expected=1)
    assert 'differs from SDK pin' in error, error
    # A missing SDK notice may not prevent ordinary building, but refuses staging.
    build, _ = configure('missing-sdk', '-DLIE_AGENT_MDNS=ON', '-DPROBE_HIDE_SDK_NOTICE=ON')
    _, error = install('missing-sdk', build, expected=1)
    assert 'require LIE_AGENT_MDNS_LICENSE' in error, error
    if args.mdns_license:
        build, _ = configure('sdk', '-DLIE_AGENT_MDNS=ON',
                             '-DLIE_AGENT_MDNS_LICENSE='+str(args.mdns_license.resolve(strict=True)))
        stage, _ = install('sdk', build)
        assert 'licenses/libsynapse-mdns-MIT.txt' in inventory(stage)
    if args.gufo_source:
        gufo = args.gufo_source.resolve(strict=True)
        build, _ = configure('gufo', '-DPROBE_CORE=ON', '-DLIE_GUFO_RUNTIME=ON',
                             '-DGUFO_SOURCE='+str(gufo))
        stage, _ = install('gufo', build)
        paths = inventory(stage)
        assert 'licenses/gufo-upstream/LICENSE' in paths
        assert 'licenses/gufo-upstream/src/models/deepseek_v4_flash/LICENSE.ds4' in paths
        invalid = root/'changed-gufo-notice'
        invalid.mkdir()
        shutil.copyfile(gufo/'LICENSE', invalid/'LICENSE')
        with (invalid/'LICENSE').open('a') as stream:
            stream.write('\nOwned negative test mutation.\n')
        _, error = configure('changed-gufo', '-DPROBE_CORE=ON', '-DLIE_GUFO_RUNTIME=ON',
                             '-DGUFO_SOURCE='+str(invalid), expected=1)
        assert 'differs from the qualified source pin' in error, error
print(json.dumps({'passed': True, 'scope': 'Notice-only CMake NONE fixtures; no provider build or inference',
                  'cases': cases}))
