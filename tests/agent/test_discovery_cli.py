# SPDX-License-Identifier: MIT
"""Actual C CLI with wrapped SDK observations and owned ephemeral metadata peers."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

binary=str(Path(sys.argv[1]).resolve())
requests=[]
failures=[]
mode='normal'
release=threading.Event()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        try:
            assert 'Authorization' not in self.headers and 'Cookie' not in self.headers
            requests.append(self.path)
            selected_mode=mode
            if selected_mode=='timeout':
                assert release.wait(5),'Owned metadata fixture was not released'
            assert self.path in ('/health/ready','/v1/models')
            status=503 if selected_mode=='not-ready' and self.path=='/health/ready' else 200
            if self.path=='/health/ready':
                value={'status':'OUT_OF_SERVICE' if status==503 else 'UP'}
            else:
                value={'data':[{'id':'metadata-only-fixture'}]}
            if selected_mode=='bad-models' and self.path=='/v1/models':
                value={'data':[{'id':7}]}
            raw=json.dumps(value).encode()
            if selected_mode=='large':
                raw=b'x'*70000
            if selected_mode=='redirect':
                status=302
            if selected_mode=='denied':
                status=401
                raw=b'DO_NOT_KEEP private error'
            self.send_response(status)
            self.send_header('Content-Type','text/plain' if selected_mode=='mime' else 'application/json')
            if selected_mode=='headers':
                self.send_header('X-Owned-Fixture','x'*17000)
            self.send_header('Content-Length',str(len(raw)))
            if status==302:
                self.send_header('Location','http://127.0.0.1:1/forbidden')
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except Exception as error:
            failures.append(repr(error))


server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread=threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='lie-agent-discovery-') as directory:
        root=Path(directory)
        environment=dict(os.environ,LIE_API_KEY='DO_NOT_SEND_CREDENTIAL',LIE_DISCOVERY_FIXTURE_PORT=str(server.server_port),
                         HTTP_PROXY='http://127.0.0.1:1',http_proxy='http://127.0.0.1:1',NO_PROXY='',no_proxy='')

        def run(*args,scenario='normal',expected=0):
            result=subprocess.run([binary,*args,'--state-dir',str(root/'no-state')],cwd=root,
                                  env=dict(environment,LIE_DISCOVERY_FIXTURE_MODE=scenario),capture_output=True,text=True,timeout=8)
            assert result.returncode==expected,(result.returncode,result.stdout,result.stderr)
            assert all(text not in result.stdout+result.stderr for text in ('AddressSanitizer','runtime error:','DO_NOT_SEND_CREDENTIAL','DO_NOT_KEEP'))
            assert not (root/'no-state').exists() and not (root/'forbidden').exists()
            return json.loads(result.stdout) if result.stdout else None

        observed=run('discover','--jsonl','--window-ms','10')
        assert observed['available'] and not observed['partial'] and len(observed['peers'])==1,observed
        peer=observed['peers'][0]
        assert peer['ready'] is None and peer['connected'] is None and not peer['identity_verified']
        assert not requests
        for scenario,available in (('empty',True),('unavailable',False),('wrong-major',False),('invalid',True),('null-record',True),('unterminated',True)):
            value=run('discover','--jsonl',scenario=scenario,expected=0 if available else 1)
            assert value['available']==available and not value['peers'],value
        partial=run('discover','--jsonl',scenario='partial')
        assert partial['partial'] and partial['resolver_failures']==1
        for args in (('discover','--window-ms','0'),('discover','--peer','invalid'),('sessions','--window-ms','10')):
            run(*args,expected=2)
        before=len(requests)
        run('discover','--jsonl','--peer','000000000000',expected=1)
        assert len(requests)==before
        for mode in ('normal','not-ready','bad-models','redirect','large','headers','mime','denied'):
            before=len(requests)
            value=run('discover','--jsonl','--peer',peer['id'][:12],'--probe-timeout-ms','1000')['selected']
            assert requests[before:]==['/health/ready','/v1/models']
            assert value['reachable'] and not value['identity_verified'] and not value['inference_qualified'] and not value['credentials_sent']
            assert value['ready']==(True if mode in ('normal','bad-models') else False if mode=='not-ready' else None),value
            assert value['model_catalog_valid']==(mode in ('normal','not-ready')),value
            if mode in ('large','headers'):
                assert value['readiness_observation']['reason']=='response_limit'
        mode='timeout'
        before=len(requests)
        value=run('discover','--jsonl','--peer',peer['id'][:12],'--probe-timeout-ms','30')['selected']
        release.set()
        assert requests[before:]==['/health/ready'] and value['ready'] is None
        assert value['readiness_observation']['reason']=='deadline_elapsed' and value['catalog_observation']['reason']=='deadline_elapsed'
        assert not failures,failures
finally:
    release.set()
    server.shutdown(); server.server_close(); thread.join()

print('Discovery CLI: explicit finite observations, unavailable/ABI refusal, metadata-only peer selection, no credentials/proxy/redirect/state, bounded replies and readiness distinct from inference; no Avahi/LAN.')
