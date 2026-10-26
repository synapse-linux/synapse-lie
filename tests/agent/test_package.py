# SPDX-License-Identifier: MIT
"""Run actual staged/archived C products; owned HTTP/tmux only, no real inference."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import threading
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('build', type=Path)
parser.add_argument('--tmux', type=Path)
parser.add_argument('--node', type=Path)
parser.add_argument('--library-dir', action='append', default=[])
parser.add_argument('--previous-binary', type=Path)
parser.add_argument('--archives', type=Path, help='Verify retained exact artifacts instead of generating temporary archives')
parser.add_argument('--qualification', type=Path, help='Expected reviewed qualification record in an assembled release archive')
args = parser.parse_args()
build = args.build.resolve(strict=True)
requests, failures = [], []

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *unused):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert self.headers.get('Authorization') == 'Bearer package-fixture-key'
            requests.append(request)
            messages = request['messages']
            at = max(i for i, message in enumerate(messages) if message['role'] == 'user')
            phase = messages[at]['content']
            assert phase.startswith('package:'), phase
            results = [message for message in messages[at+1:] if message['role'] == 'tool']
            if results:
                value = json.loads(results[-1]['content'])
                if phase == 'package:missing-helper':
                    assert 'Owned child supervisor is missing' in value['error'], value
                elif phase == 'package:codemode':
                    assert value['value']['ok'] is True and value['value']['value']['marker'] == 'installed-codemode', value
                    assert value['outcome_unknown'] is False
                elif phase != 'package:plugin':
                    assert value['exit_code'] == 0, value
                else:
                    assert 'words' in json.dumps(value), value
                delta, finish = {'content': 'Installed fixture complete.'}, 'stop'
            else:
                if phase == 'package:codemode':
                    assert any(t['function']['name'] == 'codemode' for t in request['tools'])
                    code = ('const file = await tools.read_file({path:"codemode.txt"}); '
                            'text(file); await tools.run_command({argv:["/bin/sh","-c",'
                            '"printf once >> codemode-effects.log"],timeout_ms:2000}); '
                            'return {marker:"installed-codemode"};')
                    plugins = [t['function']['name'] for t in request['tools']
                               if t['function']['name'].endswith('_measure_text')]
                    if plugins:
                        code = 'await tools['+json.dumps(plugins[0])+']({text:"one two"}); '+code
                    name, value = 'codemode', {'code': code}
                elif phase == 'package:plugin':
                    tools = [t['function']['name'] for t in request['tools']
                             if t['function']['name'].endswith('_measure_text')]
                    assert len(tools) == 1, tools
                    name, value = tools[0], {'text': 'one two'}
                else:
                    name, value = 'run_command', {'argv': ['/bin/sh', '-c',
                        'printf "%s\\n" "$1" >> effects.log', 'package-fixture', phase],
                        'timeout_ms': 3000}
                delta = {'tool_calls': [{'index': 0, 'id': 'installed_tool', 'type': 'function',
                    'function': {'name': name, 'arguments': json.dumps(value)}}]}
                finish = 'tool_calls'
            frames = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                      {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]}]
            raw = b''.join(b'data: '+json.dumps(v).encode()+b'\n\n' for v in frames)+b'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True

def eventually(function):
    until = time.monotonic()+10
    while time.monotonic() < until:
        value = function()
        if value:
            return value
        time.sleep(.03)
    raise AssertionError(('Installed condition timed out', failures))

def checked(argv, expected=0, **kwargs):
    value = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=25, **kwargs)
    assert value.returncode == expected, (argv, value.returncode, value.stdout, value.stderr)
    assert 'AddressSanitizer' not in value.stderr and 'runtime error:' not in value.stderr, value.stderr
    return value

def unpack(archive, destination):
    destination.mkdir()
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == archive.with_suffix('.gz.sha256').read_text().split()[0]
    with tarfile.open(archive, 'r:gz') as stream:
        for member in stream.getmembers():
            relative = PurePosixPath(member.name)
            assert not relative.is_absolute() and '..' not in relative.parts, member.name
            target = destination.joinpath(*relative.parts)
            assert member.isfile() or member.isdir(), member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as output:
                    shutil.copyfileobj(stream.extractfile(member), output)
                target.chmod(member.mode & 0o777)

with tempfile.TemporaryDirectory(prefix='lie-agent-package-') as temporary:
    root = Path(temporary)
    project, state = root/'project', root/'private-state'
    project.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LIE_AGENT_', 'LIE_API_'))}
    for key in ('NODE_OPTIONS', 'NODE_PATH', 'NODE_COMPILE_CACHE'):
        env.pop(key, None)
    env.update(LIE_API_KEY='package-fixture-key', TERM='xterm-256color',
               GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
    if args.library_dir:
        env['LD_LIBRARY_PATH'] = ':'.join(args.library_dir+([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    if args.tmux:
        env['LIE_AGENT_TMUX'] = str(args.tmux.resolve(strict=True))
    archives = args.archives.resolve(strict=True) if args.archives else root/'archives'
    if not args.archives:
        checked(['cpack', '--config', build/'CPackConfig.cmake', '-B', archives], env=env)
    base, = archives.glob('*-lie-agent-base.tar.gz')
    prefix1, prefix2 = root/'version one $(touch injected)', root/'version two'
    unpack(base, prefix1)
    unpack(base, prefix2)
    binary1, binary2 = prefix1/'bin/lie-agent', prefix2/'bin/lie-agent'
    metadata = json.loads((prefix1/'share/lie-agent/build.json').read_text())
    assert metadata['schema'] == 1 and metadata['release_qualified'] is bool(args.qualification)
    if args.qualification:
        qualification = args.qualification.resolve(strict=True).read_bytes()
        value = json.loads(qualification)
        assert value['schema'] == 1 and value['version'] == metadata['version']
        assert set(value['gates']) == {'G'+str(n).zfill(2) for n in range(1, 10)}
        assert all(v is True for v in value['gates'].values())
        assert metadata['qualification_record'] == 'share/lie-agent/qualification.json'
        assert (prefix1/metadata['qualification_record']).read_bytes() == qualification
        assert set(value['binaries']) == {'bin/lie-agent', 'bin/lie-agent-child'}
        for relative, expected in value['binaries'].items():
            assert relative in ('bin/lie-agent', 'bin/lie-agent-child')
            assert hashlib.sha256((prefix1/relative).read_bytes()).hexdigest() == expected
    assert metadata['inference_backend'] == 'REMOTE'
    assert json.loads(checked([binary1, '--build-info'], env=env).stdout)['inference_backend'] == 'REMOTE'
    assert not metadata['features']['native_core']
    assert metadata['state_contracts'] == {'journal': 3, 'workspace_index': 1, 'quota': 1}
    assert all(metadata['build_dependencies'].values()), metadata
    assert checked([binary1, '--version'], env=env).stdout.strip() == 'lie-agent '+metadata['version']
    for name in ['bin/lie-agent-child', 'share/man/man1/lie-agent.1',
                 'share/doc/lie-agent/INSTALL.md', 'share/doc/lie-agent/NOTICES.md',
                 'share/doc/lie-agent/licenses/LICENSE',
                 'share/doc/lie-agent/licenses/Ryu-BSL-1.0.txt',
                 'share/doc/lie-agent/licenses/ryu-source.json',
                 'share/lie-agent/examples/mcp.example.json']:
        assert (prefix1/name).is_file(), name
    notice_path = PurePosixPath(metadata['notice_inventory'])
    assert not notice_path.is_absolute() and '..' not in notice_path.parts
    inventory = json.loads(prefix1.joinpath(*notice_path.parts).read_text())
    assert inventory['schema'] == 1 and inventory['entries']
    paths = set()
    for entry in inventory['entries']:
        relative = PurePosixPath(entry['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        assert relative.parts[0] == 'licenses' and entry['path'] not in paths
        paths.add(entry['path'])
        notice = (prefix1/'share/doc/lie-agent').joinpath(*relative.parts)
        assert notice.is_file() and not notice.is_symlink()
        assert notice.stat().st_size == entry['bytes']
        assert hashlib.sha256(notice.read_bytes()).hexdigest() == entry['sha256']
        assert notice.suffix not in ('.c', '.h', '.cpp', '.hpp', '.o', '.a', '.so')
    assert isinstance(metadata['features']['gufo_runtime'], bool)
    if metadata['features']['native_core']:
        assert 'licenses/core-sources/libuv/LICENSE' in paths
        assert 'licenses/core-sources/libuv/LICENSE-extra' in paths
        assert 'licenses/core-sources/libuv-source.json' in paths
    if metadata['features']['gufo_runtime']:
        assert metadata['features']['native_core']
        for name in ('LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md',
                     'src/models/deepseek_v4_flash/LICENSE.ds4'):
            assert 'licenses/gufo-upstream/'+name in paths
        provenance = json.loads((prefix1/'share/doc/lie-agent/licenses/core-sources/gufo-source.json').read_text())
        assert provenance['commit'] == 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
        for entry in inventory['entries']:
            if entry['path'].startswith('licenses/gufo-upstream/'):
                relative = entry['path'].removeprefix('licenses/gufo-upstream/')
                assert provenance['files'][relative] == entry['sha256']
    if metadata['features']['mdns']:
        assert 'licenses/libsynapse-mdns-MIT.txt' in paths
        sdk_notice = prefix1/'share/doc/lie-agent/licenses/libsynapse-mdns-MIT.txt'
        assert hashlib.sha256(sdk_notice.read_bytes()).hexdigest() == 'fd1f109cc483c1c9a32054b974f7a5289715736d64153f0b5256bf8723380cd7'
    assert not any(p.suffix in ('.sqlite', '.db', '.gguf', '.wasm') for p in prefix1.rglob('*'))
    assert not (root/'injected').exists()
    # Producer build checks require CMake and its actual install manifest.
    # Exact retained archives must also qualify on runtime-only targets.
    if not args.archives:
        destdir = root/'destdir'
        checked(['cmake', '--install', build, '--prefix', '/usr', '--component', 'lie-agent-base'],
                env=dict(env, DESTDIR=str(destdir)))
        assert (destdir/'usr/bin/lie-agent-child').is_file()
        assert not (destdir/'usr/bin/synapse-lie-server').exists()
        assert not (destdir/'usr/share/lie-agent/extensions').exists()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    socket_path = None
    try:
        endpoint = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        def run(binary, *argv, expected=0, environment=env, state_root=state):
            return checked([binary, *argv, '--workspace', project, '--state-dir', state_root],
                           expected, cwd=project, env=environment)
        def rows(binary=binary2):
            return [json.loads(line) for line in run(binary, 'sessions', '--jsonl').stdout.splitlines()]
        def status(identifier, binary=binary2):
            return next(row for row in rows(binary) if row['id'] == identifier)
        def foreground(binary, phase, identifier=None, environment=env):
            argv = ['run', '--prompt', 'package:'+phase, '--allow-command', '--jsonl']
            argv += ['--endpoint', endpoint, '--model', 'fixture']
            if identifier:
                argv += ['--session', identifier]
            result = run(binary, *argv, environment=environment)
            events = [json.loads(line) for line in result.stdout.splitlines()]
            identifier = next(event['session'] for event in events if event['type'] == 'run.started')
            assert any(event['type'] == 'run.finished' for event in events)
            return identifier
        # Optional real older development checkpoint, never a fabricated version.
        older = args.previous_binary.resolve(strict=True) if args.previous_binary else binary1
        older_hash = hashlib.sha256(older.read_bytes()).hexdigest()
        identifier = foreground(older, 'before')
        original = status(identifier)
        assert original['owner_present'] is False
        dbpath = state/'sessions'/identifier/'journal.sqlite'
        assert dbpath.is_file()
        # Switch the executable directory and continue the same committed journal.
        foreground(binary2, 'after', identifier)
        foreground(older, 'rollback', identifier)
        assert (project/'effects.log').read_text().splitlines() == [
            'package:before', 'package:after', 'package:rollback']
        with sqlite3.connect(dbpath) as db:
            assert db.execute('SELECT count(*) FROM events WHERE kind=?', ('tool.finished',)).fetchone()[0] == 3
            frontier = db.execute('SELECT MAX(seq) FROM events').fetchone()[0]
        before = len(requests)
        invalid = run(binary2, 'run', '--session', identifier, '--prompt', 'package:invalid-profile',
                      '--jsonl', expected=2)
        assert invalid.stderr.strip(), 'Invalid foreground profile failed without a diagnostic'
        assert len(requests) == before and not invalid.stdout
        with sqlite3.connect(dbpath) as db:
            assert db.execute('SELECT MAX(seq) FROM events').fetchone()[0] == frontier
        # Missing adjacent helper must refuse dispatch, never search an old prefix.
        helper = prefix2/'bin/lie-agent-child'
        helper.rename(helper.with_suffix('.held'))
        before = len(requests)
        run(binary2, 'run', '--endpoint', endpoint, '--model', 'fixture',
            '--prompt', 'package:missing-helper', '--allow-command',
            state_root=root/'helper-fault-state')
        assert len(requests) == before+2
        assert (project/'effects.log').read_text().splitlines()[-1] == 'package:rollback'
        helper.with_suffix('.held').rename(helper)
        # Foreground tools work with absent tmux/Node; interactive startup refuses.
        absent = dict(env, LIE_AGENT_TMUX=str(root/'missing-tmux'))
        foreground(binary2, 'foreground-without-tmux', environment=absent)
        run(binary2, 'new', '--endpoint', endpoint, '--model', 'fixture', '--detach',
            expected=1, environment=absent)
        extension_archives = list(archives.glob('*-lie-agent-extensions.tar.gz'))
        if extension_archives:
            assert args.node, 'Extension qualification requires its pinned Node'
            component = root/'extensions'
            unpack(extension_archives[0], component)
            shutil.copytree(component, prefix2, dirs_exist_ok=True)
            profile = root/'plugins.json'
            installed = prefix2/'share/lie-agent/extensions'
            specification = {'schema': 1, 'node': str(args.node.resolve(strict=True)),
                'runner': str(installed/'runner.mjs'),
                'plugins': [str(installed/'compiled/examples/text-statistics/manifest.json')],
                'timeout_ms': 5000}
            profile.write_text(json.dumps(specification))
            run(binary2, 'run', '--endpoint', endpoint, '--model', 'fixture',
                '--prompt', 'package:plugin', '--plugins', profile, '--jsonl')
            specification['node'] = str(root/'missing-node')
            profile.write_text(json.dumps(specification))
            before = len(requests)
            run(binary2, 'run', '--endpoint', endpoint, '--model', 'fixture',
                '--prompt', 'package:plugin', '--plugins', profile, expected=1)
            assert len(requests) == before, 'Missing optional runtime reached inference'
            # Restore the valid explicit plugin profile for the mixed codemode run.
            specification['node'] = str(args.node.resolve(strict=True))
            profile.write_text(json.dumps(specification))
        codemode_archives = list(archives.glob('*-lie-agent-codemode.tar.gz'))
        if codemode_archives:
            assert args.node, 'Codemode qualification requires its pinned Node'
            component = root/'codemode-component'
            unpack(codemode_archives[0], component)
            shutil.copytree(component, prefix2, dirs_exist_ok=True)
            installed = prefix2/'share/lie-agent/codemode'
            configuration = root/'private codemode configuration'
            receipt = json.loads(checked([args.node, installed/'configure.mjs', configuration], env=env).stdout)
            codemode_profile = Path(receipt['profile'])
            assert codemode_profile.stat().st_mode & 0o777 == 0o600
            inventory = json.loads(Path(receipt['runtime_manifest']).read_text())
            assert all(value['root'].startswith(str(installed)+'/node_modules/') for value in inventory['records'])
            (project/'codemode.txt').write_text('installed-codemode source\n')
            mixed = ['--plugins', profile] if extension_archives else []
            run(binary2, 'run', '--endpoint', endpoint, '--model', 'fixture', '--prompt', 'package:codemode',
                '--codemode', codemode_profile, '--allow-command', '--jsonl', *mixed)
            assert (project/'codemode-effects.log').read_text() == 'once'
            before = len(requests)
            quickjs = installed/'node_modules/quickjs-wasi/quickjs.wasm'
            original = quickjs.read_bytes()
            quickjs.write_bytes(original+b'corruption')
            run(binary2, 'run', '--endpoint', endpoint, '--model', 'fixture', '--prompt', 'package:codemode',
                '--codemode', codemode_profile, expected=1)
            assert len(requests) == before, 'Changed installed runtime reached inference'
            quickjs.write_bytes(original)
            saved_profile = codemode_profile.read_bytes()
            invalid_profile = json.loads(saved_profile)
            invalid_profile['node'] = str(root/'missing-codemode-node')
            codemode_profile.write_text(json.dumps(invalid_profile))
            run(binary2, 'run', '--endpoint', endpoint, '--model', 'fixture', '--prompt', 'package:codemode',
                '--codemode', codemode_profile, expected=1)
            assert len(requests) == before, 'Missing codemode runtime reached inference'
            codemode_profile.write_bytes(saved_profile)
        if args.tmux:
            tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
            socket_path = str(Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock'))
            persistent_phase = 'package:codemode' if codemode_archives else 'package:tmux'
            persistent_profiles = ['--codemode', codemode_profile, *mixed] if codemode_archives else []
            run(binary2, 'new', '--name', 'installed-tmux', '--endpoint', endpoint,
                '--model', 'fixture', '--prompt', persistent_phase, '--allow-command', '--detach', *persistent_profiles)
            sid = next(row['id'] for row in rows() if row.get('name') == 'installed-tmux')
            current = eventually(lambda: (r if r.get('owner_present') and r['state'] == 'idle'
                                          and ((project/'codemode-effects.log').read_text() == 'onceonce'
                                               if codemode_archives else 'package:tmux' in (project/'effects.log').read_text().splitlines()) else None)
                                 if (r := status(sid)) else None)
            assert current['live_verified'] is True
            # A different installed directory can inspect and stop the same owner.
            assert status(sid, binary1)['pid'] == current['pid']
            run(binary1, 'stop', sid)
            eventually(lambda: not status(sid)['owner_present'])
            run(binary1, 'resume', sid, '--detach')
            resumed = eventually(lambda: (r if r.get('owner_present') and r['state'] == 'idle' else None)
                                 if (r := status(sid, binary1)) else None)
            assert resumed['nonce'] != current['nonce']
            run(binary2, 'stop', sid)
            eventually(lambda: not status(sid)['owner_present'])
            if codemode_archives:
                assert (project/'codemode-effects.log').read_text() == 'onceonce'
            else:
                assert (project/'effects.log').read_text().splitlines().count('package:tmux') == 1
        assert not failures, failures
        print(json.dumps({'scope': 'Installed CPU products and same-schema development replacement; NOT release downgrade or real inference',
                          'version': metadata['version'], 'features': metadata['features'],
                          'base_archive_sha256': hashlib.sha256(base.read_bytes()).hexdigest(),
                          'previous_binary_sha256': older_hash,
                          'candidate_binary_sha256': hashlib.sha256(binary2.read_bytes()).hexdigest(),
                          'actual_previous_checkpoint': bool(args.previous_binary),
                          'extension_component_executed': bool(extension_archives),
                          'codemode_component_executed': bool(codemode_archives),
                          'tmux_continuation': bool(args.tmux)}))
    finally:
        if socket_path:
            subprocess.run([str(args.tmux), '-S', socket_path, 'kill-server'], env=env,
                           capture_output=True, timeout=8)
        server.shutdown()
        server.server_close()
        thread.join()
