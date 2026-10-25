#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Qualify actual kernel ENOSPC in a private tmpfs; no persistent-disk claim."""
import argparse
from contextlib import closing
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time


def eventually(function, seconds=10):
    until = time.monotonic()+seconds
    while time.monotonic() < until:
        value = function()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('Owned qualification condition did not complete')


def qualify(binary, output, volume, name):
    outside = output/name
    outside.mkdir()
    project = outside/'project'
    project.mkdir()
    state = volume/name
    requests, failures = [], []
    worker = outside/'command.py'
    worker.write_text('''# SPDX-License-Identifier: MIT
import os,sys,time
from pathlib import Path
root=Path(sys.argv[1])
with (root/'effect.txt').open('a') as f:
 f.write('once\\n'); f.flush(); os.fsync(f.fileno())
(root/'ready').touch()
while not (root/'release').exists(): time.sleep(.01)
print('x'*131072)
''')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(data)
                if len(requests) == 1:
                    delta = {'tool_calls':[{'index':0,'id':'full_disk_command','type':'function',
                        'function':{'name':'run_command','arguments':json.dumps({'argv':[
                            sys.executable,str(worker),str(outside)],'timeout_ms':20000})}}]}
                    finish = 'tool_calls'
                else:
                    delta,finish = {'content':'Continued after explicit recovery.'},'stop'
                frames = [{'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                          {'choices':[{'index':0,'delta':{},'finish_reason':finish}]}]
                body = b''.join(b'data: '+json.dumps(f).encode()+b'\n\n' for f in frames)+b'data: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as error:
                failures.append(repr(error))
                self.close_connection = True

    environment = {key:value for key,value in os.environ.items()
                   if not key.startswith(('LIE_AGENT_','LIE_API_'))}
    environment.update(LC_ALL='C',TERM='xterm-256color',HIP_VISIBLE_DEVICES='-1',
                       ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',
                       ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:symbolize=0',
                       UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    common = ['--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
              '--model','fixture','--context','32768','--max-tokens','128','--allow-command','--jsonl']
    child = None
    filler = volume/'filler'
    record = {'binary':str(binary),'scope':'Actual tmpfs ENOSPC during owned command artifact publication'}

    def argv(*args):
        return [str(binary),*args,'--workspace',str(project),'--state-dir',str(state)]

    def invoke(*args, expected=0):
        value = subprocess.run(argv(*args),cwd=project,env=environment,capture_output=True,text=True,timeout=15)
        assert value.returncode == expected,(args,value.returncode,value.stdout,value.stderr)
        assert 'AddressSanitizer' not in value.stderr and 'runtime error:' not in value.stderr,value.stderr
        return value

    try:
        child = subprocess.Popen(argv('run',*common,'--prompt','Run the controlled command once'),
                                 cwd=project,env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        eventually(lambda:(outside/'ready').exists())
        identifier, = [p.name for p in (state/'sessions').iterdir()]
        journal = state/'sessions'/identifier/'journal.sqlite'
        with closing(sqlite3.connect(journal)) as db:
            assert db.execute('SELECT state FROM effects').fetchall() == [('dispatched',)]
        assert len(requests) == 1 and (outside/'effect.txt').read_text() == 'once\n'
        capacity = os.statvfs(volume)
        assert 0 < capacity.f_blocks*capacity.f_frsize <= 32*1048576,'Refusing to fill an unbounded filesystem'
        written = 0
        with filler.open('xb',buffering=0) as handle:
            while True:
                try:
                    written += handle.write(b'f'*65536)
                except OSError as error:
                    assert error.errno == errno.ENOSPC,error
                    record['observed_errno'] = error.errno
                    break
                assert written <= 32*1048576
        assert os.statvfs(volume).f_bavail == 0
        record.update(fill_bytes=written,free_blocks_at_release=0)
        (outside/'release').touch()
        stdout,stderr = child.communicate(timeout=20)
        (outside/'full-disk.stdout').write_text(stdout)
        (outside/'full-disk.stderr').write_text(stderr)
        record['full_disk_exit'] = child.returncode
        assert child.returncode in (1,3),(child.returncode,stdout,stderr)
        assert 'AddressSanitizer' not in stderr and 'runtime error:' not in stderr,stderr
        assert len(requests) == 1 and not failures,(len(requests),failures)
        filler.unlink()
        assert os.statvfs(volume).f_bavail > 0
        pending = json.loads(invoke('effects',identifier,'--jsonl').stdout)['effects']
        assert len(pending) == 1 and pending[0]['state'] in ('dispatched','outcome_unknown'),pending
        invoke('run',*common,'--session',identifier,expected=3)
        assert len(requests) == 1 and (outside/'effect.txt').read_text() == 'once\n'
        pending = json.loads(invoke('effects',identifier,'--jsonl').stdout)['effects']
        assert len(pending) == 1 and pending[0]['state'] == 'outcome_unknown',pending
        report = {'schema':1,'session':identifier,'operation':pending[0]['operation'],
                  'decision':'accept_unknown','note':'Observed owned effect.txt exactly once after real kernel ENOSPC; no replay authorized.'}
        report_path = outside/'reconciliation.json'
        report_path.write_text(json.dumps(report))
        invoke('reconcile',identifier,'--report',str(report_path),'--jsonl')
        invoke('run',*common,'--session',identifier,'--prompt','Continue after explicit recovery')
        assert len(requests) == 2 and (outside/'effect.txt').read_text() == 'once\n'
        assert not json.loads(invoke('effects',identifier,'--jsonl').stdout)['effects']
        checks = {}
        for database in (state/'index.sqlite',state/'quota.sqlite',journal):
            with closing(sqlite3.connect(database)) as db:
                result = db.execute('PRAGMA integrity_check').fetchall()
            assert result == [('ok',)],(database,result)
            checks[str(database.relative_to(state))] = result
        record.update(passed=True,model_requests=len(requests),effect_invocations=1,
                      explicit_unknown_reconciliation=True,integrity=checks)
    finally:
        (outside/'release').touch()
        if child and child.poll() is None:
            child.kill()
            child.communicate(timeout=25)
        if filler.exists():
            filler.unlink()
        server.shutdown()
        thread.join()
        server.server_close()
        if state.exists():
            shutil.copytree(state,outside/'recovered-state')
        (outside/'report.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-binary',required=True,type=Path)
    parser.add_argument('--asan-binary',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--inside',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.inside:
        args.output.mkdir(mode=0o700)
        command = ['unshare','--user','--map-root-user','--mount','--fork',sys.executable,
                   str(Path(__file__).resolve()),*sys.argv[1:],'--inside']
        raise SystemExit(subprocess.run(command).returncode)
    volume = args.output/'filesystem'
    volume.mkdir()
    subprocess.run(['mount','--make-rprivate','/'],check=True)
    subprocess.run(['mount','-t','tmpfs','-o','size=32m,mode=0700','tmpfs',str(volume)],check=True)
    try:
        records = [qualify(binary.resolve(strict=True),args.output,volume,name)
                   for name,binary in [('release',args.release_binary),('asan',args.asan_binary)]]
    finally:
        subprocess.run(['umount',str(volume)],check=True)
    (args.output/'report.json').write_text(json.dumps({'passed':True,'cases':records,
        'scope':'Real kernel ENOSPC in isolated32MiB tmpfs; no persistent disk or power-loss qualification',
        'tmpfs_unmounted':True,'physical_disk_full_qualified':False,'gpu_run':False},indent=2)+'\n')
    print(json.dumps(records),flush=True)


if __name__ == '__main__':
    main()
