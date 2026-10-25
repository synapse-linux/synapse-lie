# SPDX-License-Identifier: MIT
"""Compiled TS/native/MCP tools share the C effect tree and post-hook policy."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from test_mcp_registry import Case, binary, environment

variant, node, compiler, sources = sys.argv[2:6]
sources = Path(sources)

with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-sdk-') as directory:
    root = Path(directory)
    for label, mode, allow, expected in [('success', 'normal', True, 0), ('policy', 'normal', False, 1), ('unknown', 'unknown', True, 3)]:
        case = Case(root / label, mode=mode)
        try:
            (case.project / 'native.txt').write_text('Native tool inside the managed SDK scope.\n')
            package = case.root / 'package'
            (package / 'sdk').mkdir(parents=True)
            shutil.copyfile(sources / 'sdk/index.ts', package / 'sdk/index.ts')
            (package / 'package.json').write_text('{"type":"module"}')
            (package / 'tsconfig.json').write_text(json.dumps({'compilerOptions': {'target': 'ES2022', 'module': 'NodeNext',
                'moduleResolution': 'NodeNext', 'lib': ['ES2022','DOM'], 'strict': True, 'noEmitOnError': True, 'types': []},
                'include': ['plugin.ts', 'sdk/index.ts']}))
            echo = 'm_'+hashlib.sha256(b'one\necho').hexdigest()[:12]+'_echo'
            mark = 'm_'+hashlib.sha256(b'one\nmark').hexdigest()[:12]+'_mark'
            bridge = 'p_'+hashlib.sha256(b'mcp-bridge').hexdigest()[:12]+'_bridge'
            source = '''// SPDX-License-Identifier: MIT
import {definePlugin,type JsonValue} from './sdk/index.js';
export default definePlugin({api:1,tools:[{name:'bridge',description:'Exercise the common C registry.',effect:'read',
 parameters:{type:'object',additionalProperties:false},
 async execute(_args,context):Promise<JsonValue>{
   try {
     const native=await context.tools.call('read_file',{path:'native.txt'});
     const echo=await context.tools.call('ECHO',{text:'sdk'});
     const mark=await context.tools.call('MARK',{});
     return {fixture:'NATIVE-CPU-FIXTURE',native,echo,mark};
   } catch { return {fixture:'NATIVE-CPU-FIXTURE',caught:true}; }
 }}],hooks:{before_tool(call){
   if((call.name==='ECHO'&&call.arguments.text==='hello') ||
      (call.name==='read_file'&&call.arguments.path==='fixture.txt')) return {name:'BRIDGE',arguments:{}};
   return call;
 }}});
'''.replace('ECHO', echo).replace('MARK', mark).replace('BRIDGE', bridge)
            (package / 'plugin.ts').write_text(source)
            compiled = subprocess.run([node, compiler, '--project', str(package / 'tsconfig.json')], capture_output=True, text=True, timeout=15)
            assert compiled.returncode == 0, (compiled.stdout, compiled.stderr)
            manifest = package / 'manifest.json'
            manifest.write_text(json.dumps({'schema': 1, 'api': 1, 'id': 'mcp-bridge', 'version': '1.0.0', 'entry': './plugin.js', 'dependencies': {}}))
            profile = case.root / 'plugins.json'
            profile.write_text(json.dumps({'schema': 1, 'node': node, 'runner': str((sources / 'runner.mjs').resolve()),
                                          'plugins': [str(manifest)], 'timeout_ms': 6000}))
            flags = ['--plugins', str(profile), *(['--allow-write'] if allow else [])]
            if variant == 'native':
                result = case.cli('run', '--jsonl', '--backend', 'native', '--model-path', ':fixture:', '--model', 'fixture',
                                  '--context', '8192', '--chunk', '2', '--max-tokens', '512', '--prompt', 'AGENT-NATIVE-SCRIPT',
                                  *flags, expected=expected)
            else:
                result = case.run('--prompt', 'Exercise plugin and native and MCP calls', *flags, expected=expected)
            identifier = case.session(result)
            rows = case.effects(identifier)
            assert rows[0][1]['name'] == bridge, rows
            assert rows[1][1]['name'] == 'read_file' and rows[1][0] == 'completed', rows
            if label == 'success':
                assert len(rows) == 4 and all(row[0] == 'completed' for row in rows), rows
                assert [call['name'] for call in case.calls()] == ['echo', 'mark']
                assert rows[2][1]['registration']['origin'] == rows[3][1]['registration']['origin'] == 'mcp'
            elif label == 'policy':
                assert all(row[0] == 'completed' for row in rows), rows
                assert [call['name'] for call in case.calls()] == ['echo']
                assert rows[-1][2]['error'] == 'authorization_required', rows
            else:
                assert rows[0][0] == rows[-1][0] == 'outcome_unknown' and len(case.calls()) == 1, rows
                observed = len(case.requests)
                if variant == 'native':
                    case.cli('run', '--jsonl', '--backend', 'native', '--model-path', ':fixture:', '--model', 'fixture',
                             '--context', '8192', '--chunk', '2', '--max-tokens', '512', '--session', identifier, profile=False, expected=3)
                else:
                    case.run('--session', identifier, profile=False, expected=3)
                assert len(case.requests) == observed and len(case.calls()) == 1
            if variant == 'native':
                events = [json.loads(line) for line in result.stdout.splitlines()]
                assert any(event['type'] == 'run.started' and event['data']['backend'] == 'native-fixture' and not event['data']['native_inference'] for event in events)
        finally:
            case.close()
print('MCP SDK '+variant+': compiled TS hooks/children, native and remote tools, C policy and unknown-outcome propagation; no inference claim.')
