# SPDX-License-Identifier: MIT
"""Private image terminal tickets: revocation and refusal never signal a peer."""
import importlib.util
import json
import os
import pty
import signal
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

helper=Path(__file__).resolve().parents[2]/'packaging/agent/private/client-owner.py'
spec=importlib.util.spec_from_file_location('owner',helper);owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
nonce='1'*36

class Tickets(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='lie-private-client-');self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'ticket';self.record={'state':'pending','nonce':nonce};self.write()
    def write(self):
        self.path.write_text(json.dumps(self.record));self.path.chmod(0o600)
    def call(self,mode,expected=0,token=nonce):
        result=subprocess.run([sys.executable,str(helper),mode,str(self.path),token,sys.executable,sys.executable],capture_output=True,text=True,timeout=3)
        self.assertEqual(result.returncode,expected,(result.stdout,result.stderr));return result
    def test_pending_retirement_revokes_late_start(self):
        self.call('retire');self.assertFalse(self.path.exists());self.call('start',4);self.assertFalse(self.path.exists())
    def test_absent_retirement_is_idempotent(self):
        self.path.unlink();self.call('retire');self.assertFalse(self.path.exists())
    def test_wrong_nonce_preserves_ticket(self):
        before=self.path.read_bytes();self.call('retire',4,token='2'*36);self.assertEqual(self.path.read_bytes(),before)
    def test_closed_ticket_never_executes(self):
        self.record['state']='closed';self.write();self.call('start',4)
    def test_symlink_and_public_ticket_refused(self):
        self.path.chmod(0o666);self.call('retire',4);self.path.chmod(0o600)
        other=self.path.with_name('linked');self.path.rename(other);self.path.symlink_to(other);self.call('retire',4);self.assertTrue(other.exists())
    def test_oversized_ticket_refused(self):
        self.path.write_text(' '*4097);self.call('retire',4);self.assertTrue(self.path.exists())
    def test_unknown_state_refused(self):
        self.record['state']='unknown';self.write();self.call('retire',4)
    def test_verified_child_retires_via_pidfd(self):
        pid,fd=pty.fork()
        if not pid:
            os.execve(sys.executable,[sys.executable,str(helper),'start',str(self.path),nonce,'/bin/sleep','/bin/sleep','30'],os.environ)
        reaped=False
        try:
            end=time.monotonic()+3
            while time.monotonic()<end:
                value=json.loads(self.path.read_text())
                if value.get('state')=='active' and Path(f'/proc/{pid}/exe').resolve()==Path('/bin/sleep').resolve():break
                time.sleep(.02)
            else:self.fail('Owned fixture did not exec')
            result=subprocess.run([sys.executable,str(helper),'retire',str(self.path),nonce,'/bin/sleep','/bin/sleep'],capture_output=True,text=True,timeout=3)
            self.assertEqual(result.returncode,0,result.stderr)
            ended,status=os.waitpid(pid,0);reaped=True
            self.assertEqual(ended,pid);self.assertTrue(os.WIFSIGNALED(status));self.assertEqual(os.WTERMSIG(status),signal.SIGTERM)
            self.assertFalse(self.path.exists())
        finally:
            os.close(fd)
            if not reaped:
                try:os.kill(pid,signal.SIGTERM)
                except ProcessLookupError:pass
                os.waitpid(pid,0)
    def test_unowned_process_is_never_signalled(self):
        pid=os.getpid();self.record.update(state='active',pid=pid,ticks=owner.process(pid)['ticks'],binary=sys.executable);self.write()
        self.call('retire',4);self.assertTrue(self.path.exists());self.assertIsNotNone(owner.process(pid))

if __name__=='__main__':unittest.main()
