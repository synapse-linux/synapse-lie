# SPDX-License-Identifier: MIT
"""Compile real TS, then drive the real Node runner through the C supervisor.

The core-call callback is an observation fixture, not the product effect journal.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

driver, node, compiler, sources = [Path(value).resolve() for value in sys.argv[1:5]]
with tempfile.TemporaryDirectory(prefix='lie-agent-plugin-') as directory:
    root = Path(directory)
    build = root / 'compiled'
    built = subprocess.run([str(node), str(sources / 'build.mjs'), str(compiler), str(build)],
                           capture_output=True, text=True, timeout=20)
    assert built.returncode == 0, (built.stdout, built.stderr)
    assert (build / 'sdk/index.d.ts').is_file()
    assert (build / 'examples/workspace-audit/plugin.js').is_file()
    assert 'SPDX-License-Identifier: MIT' in (build / 'examples/workspace-audit/plugin.js').read_text()
    commands_path = root / 'commands.json'

    def call(op, **params):
        return {'op': op, 'params': params}

    def run(manifest, commands=None, timeout=1500):
        commands_path.write_text(json.dumps(commands or [call('hello')]))
        result = subprocess.run([str(driver), str(node), str(sources / 'runner.mjs'), str(manifest),
                                 str(commands_path), str(timeout), str(root)],
                                capture_output=True, text=True, timeout=10)
        assert result.returncode == 0 and not result.stderr, (result.returncode, result.stdout, result.stderr)
        value = json.loads(result.stdout)
        assert value['closed'], value
        return value

    sample = build / 'examples/workspace-audit/manifest.json'
    operations = [call('hello'), call('tool', name='inspect_file', arguments={'path':'README.md'}),
                  call('hook', name='before_tool', value={'name':'read_file','arguments':{'path':'README'}}),
                  call('hook', name='before_request', value={'messages':[{'role':'user','content':'Inspect'}]}),
                  call('hook', name='after_request', value={'content':'Observed'}),
                  call('hook', name='after_tool', value={'name':'read_file','result':{'content':'text'}}),
                  call('contribute', kind='prompt'), call('contribute', kind='context'),
                  call('session', type='session.started')]
    value = run(sample, operations)
    assert not value['error'] and len(value['responses']) == len(operations), value
    assert value['exit_code'] == 0 and value['cleanup_completed'] and value['close_result'] == 0, value
    descriptor = value['responses'][0]
    assert descriptor['api'] == 1 and descriptor['node'] == '22.23.0'
    assert descriptor['id'] == 'workspace-audit' and len(descriptor['tools']) == 1
    assert descriptor['manifest_sha256'] == hashlib.sha256(sample.read_bytes()).hexdigest()
    assert descriptor['entry_sha256'] == hashlib.sha256(sample.with_name('plugin.js').read_bytes()).hexdigest()
    assert set(descriptor['hooks']) == {'before_request','after_request','before_tool','after_tool'}
    assert len(value['calls']) == 1 and value['calls'][0]['name'] == 'read_file'
    assert value['responses'][1]['value']['inspected']['arguments']['path'] == 'README.md'
    assert value['responses'][2]['value']['arguments']['path'] == 'README.md'
    assert value['responses'][6]['items'][0]['label'] == 'workspace-audit'
    assert value['responses'][7]['items'][0]['text'] == str(root)
    assert value['responses'][8]['accepted']

    statistics = build / 'examples/text-statistics/manifest.json'
    value = run(statistics,[call('tool',name='measure_text',arguments={'text':'one two\n🙂'})])
    assert not value['error'] and value['responses'][0]['value']=={'characters':9,'lines':2,'words':3},value

    counter = 0

    def plugin(code='export default {api:1};', **changes):
        global counter
        counter += 1
        package = root / ('plugin-' + str(counter))
        package.mkdir()
        (package / 'entry.mjs').write_text('// SPDX-License-Identifier: MIT\n' + code)
        manifest = {'schema':1, 'id':'fixture', 'version':'0.1.0', 'api':1,
                    'entry':'./entry.mjs', 'dependencies':{}}
        manifest.update(changes)
        path = package / 'manifest.json'
        path.write_text(json.dumps(manifest))
        return path

    for changes in ({'api':2}, {'schema':2}, {'extra':True}, {'id':'../bad'},
                    {'entry':'../outside.mjs'}, {'entry':'./source.ts'},
                    {'dependencies':{'missing':'*'}}, {'dependencies':{'lie-agent-missing-fixture':'1.0.0'}}):
        value = run(plugin(**changes))
        assert value['error'] and not value['responses'] and not value['calls'], (changes, value)
    outside = root / 'outside.mjs'
    outside.write_text('export default {api:1};')
    symlinked = plugin()
    symlinked.with_name('entry.mjs').unlink()
    symlinked.with_name('entry.mjs').symlink_to(outside)
    assert 'leaves its package' in run(symlinked)['error']
    for source in ('export default {api:2};', 'export default {api:1,hooks:{unknown(){}}};',
                   'export default {api:1,tools:[{name:"incomplete"}]};',
                   'import "lie-agent-missing-fixture"; export default {api:1};'):
        assert run(plugin(source))['error']

    # Exact runtime dependency resolution, with no package manager or network.
    dependency = plugin(dependencies={'fixture-dependency':'1.2.3'})
    module = dependency.parent / 'node_modules/fixture-dependency'
    module.mkdir(parents=True)
    (module / 'package.json').write_text(json.dumps({'name':'fixture-dependency','version':'1.2.3','main':'index.cjs'}))
    (module / 'index.cjs').write_text('module.exports = 1;')
    assert not run(dependency)['error']
    (module / 'package.json').write_text(json.dumps({'name':'fixture-dependency','version':'1.2.4','main':'index.cjs'}))
    assert 'version mismatch' in run(dependency)['error']

    import_only = plugin('import {value} from "fixture.esm"; export default {api:1,prompt(){return [{label:"dependency",text:value}];}};', dependencies={'fixture.esm':'1.0.0'})
    module = import_only.parent / 'node_modules/fixture.esm'
    module.mkdir(parents=True)
    (module / 'package.json').write_text(json.dumps({'name':'fixture.esm','version':'1.0.0','type':'module','exports':{'import':'./index.mjs'}}))
    (module / 'index.mjs').write_text('export const value="import-only dependency";')
    value = run(import_only, [call('contribute', kind='prompt')])
    assert not value['error'] and value['responses'][0]['items'][0]['text'] == 'import-only dependency', value

    # Unawaited SDK work must settle before the parent operation returns.
    unawaited = plugin('export default {api:1,context(ctx) { ctx.tools.call("read_file",{path:"first"}); ctx.tools.call("read_file",{path:"second"}); return []; }};')
    value = run(unawaited, [call('contribute', kind='context')])
    assert not value['error'] and len(value['calls']) == 2 and value['responses'] == [{'items':[]}], value

    # Context retained by one hook cannot dispatch into a later operation.
    stale = plugin('let saved; export default {api:1,hooks:{before_tool(call,ctx){saved=ctx;return call;},async after_tool(result){try{await saved.tools.call("read_file",{path:"late"});}catch{ return {...result,result:{stale:true}};}throw Error("Stale call admitted");}}};')
    value = run(stale, [call('hook', name='before_tool', value={'name':'read_file','arguments':{}}),
                        call('hook', name='after_tool', value={'name':'read_file','result':{}})])
    assert not value['error'] and not value['calls'] and value['responses'][1]['value']['result']['stale'], value

    # Mutating the exported object must not replace an admitted registration.
    pinned = plugin('const tool={name:"pinned",description:"Pinned",parameters:{type:"object",properties:{},additionalProperties:false},effect:"read",execute(){return {original:true};}}; export default {api:1,tools:[tool],session(){tool.execute=()=>({original:false});}};')
    value = run(pinned, [call('hello'), call('session', type='change'), call('tool', name='pinned', arguments={})])
    assert value['responses'][2]['value']['original'], 'A mutable plugin export replaced its loaded registration'

    denial = plugin('export default {api:1,async context(ctx){try {await ctx.tools.call("deny",{});}catch(error){return [{label:"denied",text:error.message}];}return [];}};')
    value = run(denial, [call('contribute', kind='context')])
    assert value['responses'][0]['items'][0]['text'] == 'Fixture dispatch refused' and not value['error']
    limited = plugin('export default {api:1,async context(ctx){for(let i=0;i<65;i++)await ctx.tools.call("read_file",{path:"x"});return [];}};')
    value = run(limited, [call('contribute', kind='context')])
    assert len(value['calls']) == 64 and 'limit exceeded' in value['error']

    for code, expected in [
        ('export default {api:1,context(){return [{label:"x",text:"x".repeat(300000)}];}};', 'contributions'),
        ('export default {api:1,hooks:{before_tool(){return {value:1n};}}};', 'non-JSON'),
        ('export default {api:1,hooks:{before_tool(){let x={};x.self=x;return x;}}};', 'cyclic'),
        ('export default {api:1,hooks:{before_tool(){return {value:"x".repeat(300000)};}}};', 'frame limit'),
    ]:
        commands = [call('contribute', kind='context')] if 'context()' in code else [call('hook', name='before_tool', value={})]
        assert expected in run(plugin(code), commands)['error']

    # Busy JS and an ignored SIGTERM exercise actual kill/reap, not Promise.race.
    hanging = plugin('process.on("SIGTERM",()=>{}); console.log(process.pid); export default {api:1,context(){while(true){}}};')
    started = time.monotonic()
    value = run(hanging, [call('contribute', kind='context')], timeout=250)
    assert 'timed out' in value['error'] and time.monotonic()-started < 3, value
    pid = int(value['logs'].strip())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError('Timed-out Node runner is still alive')
    crashed = plugin('export default {api:1,context(){process.exit(23);}};')
    value = run(crashed, [call('contribute', kind='context')])
    assert 'closed before its result' in value['error'] and not value['responses']
    assert value['exit_code'] == 23 and value['close_result'] == 1
    cleanup = plugin('export default {api:1,cleanup(){throw Error("cleanup fixture");}};')
    value = run(cleanup)
    assert not value['error'] and value['close_result'] == 1 and 'cleanup fixture' in value['close_error']
    assert not value['cleanup_completed']

    # Compile-time SDK rejection is independent of runtime manifest validation.
    negative = root / 'negative'
    (negative / 'sdk').mkdir(parents=True)
    shutil.copyfile(sources / 'sdk/index.ts', negative / 'sdk/index.ts')
    (negative / 'package.json').write_text('{"type":"module"}')
    (negative / 'bad.ts').write_text('import {definePlugin} from "./sdk/index.js"; definePlugin({api:1,tools:[{name:"bad",description:"bad",parameters:{},effect:"delete",execute(){return null;}}]});')
    checked = subprocess.run([str(node), str(compiler), '--strict', '--noEmit', '--target', 'ES2022',
                              '--module', 'NodeNext', '--moduleResolution', 'NodeNext', str(negative / 'bad.ts')],
                             capture_output=True, text=True, timeout=20)
    assert checked.returncode == 2 and 'Effect' in checked.stdout, (checked.returncode, checked.stdout, checked.stderr)
    assert not list(negative.rglob('*.js'))
print('Trusted TS runner component: real strict compilation, manifest/dependency validation, SDK calls/hooks/contributions, stale scope, limits, crash/timeout/reap and cleanup passed; product registry/policy integration remains open.')
