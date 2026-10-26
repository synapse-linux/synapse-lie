# SPDX-License-Identifier: MIT
"""Kill an actual codemode C owner and retain leases until both child trees exit."""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import sys
import time

from test_mcp_registry import eventually


def qualify_owner_loss(product, binary, environment, native=False, tmux=None):
    # This test becomes the subreaper of its own descendants only. Exact pidfds
    # below identify owned fixture processes; no foreign process is signalled.
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(36,1,0,0,0) == 0
    libc.pidfd_open.argtypes = [ctypes.c_int,ctypes.c_uint]
    libc.pidfd_send_signal.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_uint]

    def pidfd_open(pid):
        fd = libc.pidfd_open(pid,0)
        if fd < 0:
            raise OSError(ctypes.get_errno(),'Cannot open owned fixture pidfd')
        return fd

    def pidfd_signal(fd, number):
        if libc.pidfd_send_signal(fd,number,None,0):
            error = ctypes.get_errno()
            if error == 3:
                raise ProcessLookupError(error,'Owned fixture process exited')
            raise OSError(error,'Cannot signal owned fixture pidfd')
    escaped = product.root/'escaped.py'
    escaped.write_text('''# SPDX-License-Identifier: MIT
import os, signal, sys, time
from pathlib import Path
root=Path(sys.argv[1])
signal.signal(signal.SIGTERM,signal.SIG_IGN)
(root/'escaped-ready').write_text(str(os.getpid()))
while not (root/'release').exists(): time.sleep(0.01)
(root/'late-effect').write_text('Escaped process outlived the codemode owner')
''')
    worker = product.root/'command.py'
    worker.write_text('''# SPDX-License-Identifier: MIT
import json, os, signal, subprocess, sys, time
from pathlib import Path
root=Path(sys.argv[1])
signal.signal(signal.SIGTERM,signal.SIG_IGN)
os.setpgid(0,os.getpgid(os.getppid()))
child=subprocess.Popen([sys.executable,%s,str(root)],start_new_session=True)
while not (root/'escaped-ready').exists(): time.sleep(0.001)
with (root/'invocations').open('a') as output: output.write('once\\n')
value={'command':os.getpid(),'command_supervisor':os.getppid(),'escaped':child.pid}
pending=root/'ready.tmp'; pending.write_text(json.dumps(value)); pending.replace(root/'ready.json')
while not (root/'release').exists(): time.sleep(0.01)
(root/'late-effect').write_text('Command outlived the codemode owner')
''' % repr(str(escaped)))
    code = 'await tools.run_command('+json.dumps({'argv':[sys.executable,str(worker),str(product.project)],
                                                'timeout_ms':60000})+'); return {done:true};'
    product.code = code
    native_call = product.root/'native-call.txt'
    previous_call = environment.get('LIE_AGENT_FIXTURE_CODEMODE_CALL')
    environment['LIE_AGENT_FIXTURE_CODEMODE_CALL'] = str(native_call)
    native_call.write_text('<tool_call>'+json.dumps({'name':'codemode','arguments':{'code':code}})+'</tool_call>')
    connection = (['--model-path',':fixture:','--chunk','2'] if native else
                  ['--endpoint',f'http://127.0.0.1:{product.server.server_port}/v1/chat/completions'])
    prompt = 'AGENT-NATIVE-CODEMODE' if native else 'Hold the codemode child through owner death'
    args = ['run','--jsonl',*connection,
            '--model','fixture','--context','32768','--max-tokens','512']
    process,identifier = None,None
    clients = []
    tag = hashlib.sha256(str(product.state.resolve()).encode()).hexdigest()[:16]
    managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
    owned = {}
    reaped = set()
    exits = {}
    refusals = 0
    early_restart = False
    signal_observation = None
    death_message = None

    def proc(pid):
        return Path(f'/proc/{pid}')

    def fields(pid):
        return (proc(pid)/'stat').read_text().rsplit(')',1)[1].split()

    def signal_owned(label, number):
        pidfd_signal(owned[label][1],number)

    def terminal():
        pid,fd = pty.fork()
        if not pid:
            os.chdir(product.project)
            os.execve(binary,[binary,'attach',identifier,'--state-dir',str(product.state)],environment)
        os.set_blocking(fd,False)
        client = [pid,fd]
        clients.append(client)
        eventually(lambda:product.status(identifier)['clients'] == 1)
        return client

    def close_client(client):
        os.close(client[1])
        eventually(lambda:os.waitpid(client[0],os.WNOHANG)[0] == client[0])
        clients.remove(client)
        eventually(lambda:product.status(identifier)['clients'] == 0)

    def pane(value):
        result = subprocess.run([tmux,'-S',str(managed),'display-message','-p','-t','lie_'+identifier,value],
                                capture_output=True,text=True,timeout=3)
        assert result.returncode == 0,(result.returncode,result.stderr)
        return result.stdout.strip()

    def pane_signal():
        nonlocal signal_observation,death_message
        observed = pane('#{pane_dead_signal}')
        if observed:
            signal_observation = 'pane_dead_signal'
            return observed
        # Upstream 3.2 has no pane_dead_signal format. server-fn.c renders
        # WTERMSIG through sig2name directly in its retained dead-pane message.
        # Verify that actual message; a successful signal request alone is not
        # exit evidence. Keep the structured assertion on newer tmux versions.
        version = subprocess.run([tmux,'-V'],capture_output=True,text=True,timeout=3,check=True)
        assert version.stdout.strip() == 'tmux 3.2',version.stdout
        result = subprocess.run([tmux,'-S',str(managed),'capture-pane','-p','-t','lie_'+identifier],
                                capture_output=True,text=True,timeout=3,check=True)
        for line in result.stdout.splitlines():
            if line.startswith('Pane is dead (signal '+str(int(signal.SIGKILL))+', ') and line.endswith(')'):
                signal_observation = 'tmux-3.2-native-death-message'
                death_message = line
                return str(int(signal.SIGKILL))
        return None

    def assert_locked(guard):
        with guard.open('rb') as handle:
            try:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return
        raise AssertionError('Writer lease released before the owned codemode/command trees retired')

    def reap(label):
        pid = owned[label][0]
        def terminal():
            if proc(pid).exists() and fields(pid)[0] == 'Z':
                found,status = os.waitpid(pid,os.WNOHANG)
                return (found,status) if found else None
            return None
        found,status = eventually(terminal)
        assert found == pid
        reaped.add(label)
        exits[label] = os.waitstatus_to_exitcode(status)
        allowed = (-signal.SIGKILL,-signal.SIGHUP) if tmux else (-signal.SIGKILL,)
        assert exits[label] in allowed,(label,exits)

    try:
        if tmux:
            created = product.agent('new','--detach',*args[1:],'--prompt',prompt,'--allow-command',
                                    '--codemode',str(product.profile),profiles=False)
            identifier = json.loads(created.stdout)['id']
        else:
            process = subprocess.Popen(product.argv(*args,'--prompt',prompt,'--allow-command','--codemode',str(product.profile),profiles=False),
                                       cwd=product.project,env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        ready = eventually(lambda:json.loads((product.project/'ready.json').read_text())
                           if (product.project/'ready.json').exists() else None)
        session_dir, = (product.state/'sessions').iterdir()
        identifier = session_dir.name
        guard = session_dir/'owner.lock'
        initial = product.status(identifier) if tmux else None
        owner_pid = initial['pid'] if tmux else process.pid
        helpers = [int(pid) for pid in (proc(owner_pid)/f'task/{owner_pid}/children').read_text().split()]
        host = str(Path(json.loads(product.profile.read_text())['host'])).encode()
        node_helper, = [pid for pid in helpers if host in (proc(pid)/'cmdline').read_bytes().split(b'\0')]
        node_pid, = [int(pid) for pid in (proc(node_helper)/f'task/{node_helper}/children').read_text().split()]
        ready.update(codemode_supervisor=node_helper,codemode_host=node_pid)
        for label,pid in ready.items():
            owned[label] = (pid,pidfd_open(pid))
        owned['owner'] = (owner_pid,pidfd_open(owner_pid))
        for label in ('command_supervisor','codemode_supervisor'):
            pid = ready[label]
            assert int(fields(pid)[1]) == owner_pid
            assert (proc(pid)/'exe').resolve() == Path(binary).with_name('lie-agent-child').resolve()
        assert int(fields(node_pid)[1]) == node_helper and host in (proc(node_pid)/'cmdline').read_bytes().split(b'\0')
        for label in ('command','command_supervisor','codemode_supervisor','codemode_host'):
            observed = os.stat(proc(ready[label])/'fd/4')
            assert (observed.st_dev,observed.st_ino) == (guard.stat().st_dev,guard.stat().st_ino),label
        rows,edges,_ = product.rows(identifier)
        assert len(rows) == 2 and len(edges) == 1 and all(row[1] == 'dispatched' for row in rows),rows
        assert rows[0][2]['name'] == 'codemode' and rows[1][2]['name'] == 'run_command'
        assert edges == [(rows[1][0],rows[0][0])]
        if tmux:
            assert initial['state'] == 'running' and int(pane('#{pane_pid}')) == owner_pid
            original_pane = pane('#{pane_id}')
            client = terminal()
            close_client(client)
        frozen = ('codemode_host',) if tmux else ('command_supervisor','codemode_supervisor','codemode_host')
        for label in frozen:
            signal_owned(label,signal.SIGSTOP)
            eventually(lambda label=label:fields(ready[label])[0] == 'T')
        signal_owned('owner',signal.SIGKILL)
        if tmux:
            eventually(lambda:pane('#{pane_dead}') == '1' and not proc(owner_pid).exists())
            observed_signal = eventually(pane_signal)
            assert observed_signal == str(int(signal.SIGKILL)),observed_signal
            owner_exit = -int(observed_signal)
        else:
            output,diagnostics = process.communicate(timeout=8)
            assert process.returncode == -signal.SIGKILL,(process.returncode,output,diagnostics)
            assert 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics,diagnostics
            owner_exit = process.returncode
        count = len(product.requests)
        assert count == (0 if native else 1)

        def refuse_while_owned():
            nonlocal refusals
            assert_locked(guard)
            refused = product.agent(*args,'--session',identifier,profiles=False,expected=1)
            assert 'live owner' in refused.stderr,refused.stderr
            refusals += 1
            assert len(product.requests) == count and (product.project/'invocations').read_text() == 'once\n'
            assert all(row[1] == 'dispatched' for row in product.rows(identifier)[0])

        if tmux:
            # Session-leader death can orphan a stopped process group and send
            # HUP/CONT. Observe natural cleanup rather than assuming the two
            # supervisors stay stopped. Admission may race completed cleanup,
            # but success is valid only after every old process actually exits.
            def no_live_old_processes():
                return all(not proc(pid).exists() or fields(pid)[0] == 'Z' for pid,_ in owned.values())
            with guard.open('rb') as handle:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    assert no_live_old_processes(),'Lease released with a live old process'
            attempted = subprocess.run(product.argv('resume',identifier,'--detach',profiles=False),cwd=product.project,
                                       env=environment,capture_output=True,text=True,timeout=12)
            assert attempted.returncode in (0,1),(attempted.returncode,attempted.stdout,attempted.stderr)
            assert 'AddressSanitizer' not in attempted.stderr and 'runtime error:' not in attempted.stderr,attempted.stderr
            if attempted.returncode == 0:
                assert no_live_old_processes(),'Replacement owner admitted before old children retired'
                early_restart = True
            else:
                refusals += 1
                assert 'owner' in attempted.stderr,attempted.stderr
                assert pane('#{pane_id}') == original_pane and pane('#{pane_dead}') == '1'
                assert pane_signal() == str(int(signal.SIGKILL))
            for label in ('command_supervisor','codemode_supervisor'):
                reap(label)
        else:
            refuse_while_owned()
            # Retire the command branch first. A separately frozen codemode
            # host must still retain its lease and refuse a replacement owner.
            signal_owned('command_supervisor',signal.SIGCONT)
            reap('command_supervisor')
            assert not proc(ready['command']).exists() and not proc(ready['escaped']).exists()
            refuse_while_owned()
            # The supervisor must retire even a stopped Node/QuickJS host.
            signal_owned('codemode_supervisor',signal.SIGCONT)
            reap('codemode_supervisor')
        assert not proc(node_pid).exists()
        assert not proc(ready['command']).exists() and not proc(ready['escaped']).exists()
        if not early_restart:
            with guard.open('rb') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if tmux:
            if not early_restart:
                product.agent('resume',identifier,'--detach',profiles=False)
            restarted = eventually(lambda:(view := product.status(identifier))['needs_reconciliation'] and view)
            assert restarted['pid'] != owner_pid and restarted['nonce'] != initial['nonce']
            product.agent('resume',identifier,'--detach',profiles=False,expected=1)
        else:
            for _ in range(2):
                product.agent(*args,'--session',identifier,profiles=False,expected=3)
        recovered,edges,events = product.rows(identifier)
        assert len(recovered) == 2 and all(row[1] == 'outcome_unknown' for row in recovered),recovered
        assert [row[0] for row in recovered] == [row[0] for row in rows]
        assert len(product.requests) == count and not product.case.calls()
        assert not (product.project/'late-effect').exists()

        # Resolve the child from the controlled invocation/exit evidence, then
        # explicitly accept the interrupted script's uncertainty. No decision
        # restarts it; only a new prompt below may run different code.
        for row,decision in ((recovered[1],'observed'),(recovered[0],'accept_unknown')):
            report = {'schema':1,'session':identifier,'operation':row[0],'decision':decision,
                      'note':'Inspected the owned invocation counter and exact child-supervisor exits; no replay authorized.'}
            if decision == 'observed':
                report['result'] = {'exit_code':128-exits['command_supervisor'],'invocations':1}
            path = product.root/(row[0]+'.json')
            path.write_text(json.dumps(report))
            product.agent('reconcile',identifier,'--report',str(path),'--jsonl',profiles=False)
        assert len(product.requests) == count and (product.project/'invocations').read_text() == 'once\n'
        product.code = 'return await tools.read_file({path:"a.txt"});'
        native_call.write_text('<tool_call>'+json.dumps({'name':'codemode','arguments':{'code':product.code}})+'</tool_call>')
        if tmux:
            client = terminal()
            while select.select([client[1]],[],[],0)[0]:
                os.read(client[1],65536)
            os.write(client[1],(prompt+'\n').encode())
            eventually(lambda:len(product.requests) == 3 and product.status(identifier)['state'] == 'idle')
            assert product.status(identifier)['pid'] == restarted['pid']
            close_client(client)
            product.agent('stop',identifier,profiles=False)
        else:
            product.agent(*args,'--session',identifier,'--prompt',prompt,profiles=False)
        settled,_,events = product.rows(identifier)
        assert len(settled) == 4 and all(row[1] == 'completed' for row in settled),settled
        assert settled[0][3]['decision'] == 'accept_unknown' and settled[0][3]['outcome_unknown']
        assert settled[3][2]['name'] == 'read_file' and settled[2][3]['value']['ok']
        assert (product.project/'invocations').read_text() == 'once\n' and not (product.project/'late-effect').exists()
        assert len(product.requests) == (0 if native else 3) and not product.case.calls()
        if native:
            assert any(kind == 'run.started' and data['backend'] == 'native-fixture'
                       and not data['native_inference'] for kind,data in events)
        return {'backend':'native-synthetic' if native else 'http-synthetic','owner_exit':owner_exit,
                'supervisor_exits':exits,'refused_recovery_attempts':refusals,
                'separate_command_and_host_retirement_barriers':not bool(tmux),
                'both_dispatched_operations_recovered_unknown':True,'command_invocations':1,
                'explicit_child_then_parent_reconciliation':True,'fresh_read_after_recovery':True,
                'tmux_closed_pty_before_owner_loss':bool(tmux),'tmux_recovery_has_new_owner_nonce':bool(tmux),
                'tmux_pane_dead_signal':observed_signal if tmux else None,
                'tmux_signal_observation':signal_observation,
                'tmux_death_message':death_message,
                'original_weight_inference':False}
    finally:
        if process and process.poll() is None:
            process.kill()
            process.communicate(timeout=8)
        for label,(_,fd) in owned.items():
            if label not in reaped:
                for number in (signal.SIGCONT,signal.SIGKILL):
                    try:
                        pidfd_signal(fd,number)
                    except ProcessLookupError:
                        pass
            os.close(fd)
        for pid,fd in clients:
            os.close(fd)
            try:
                os.kill(pid,signal.SIGTERM)
                os.waitpid(pid,0)
            except ProcessLookupError:
                pass
        if tmux:
            try:
                if identifier:
                    product.agent('stop',identifier,profiles=False)
            finally:
                if managed.exists():
                    subprocess.run([tmux,'-S',str(managed),'kill-server'],capture_output=True,timeout=5)
        end = time.monotonic()+5
        while time.monotonic() < end:
            try:
                pid,_ = os.waitpid(-1,os.WNOHANG)
            except ChildProcessError:
                break
            if not pid:
                time.sleep(.01)
        if previous_call is None:
            environment.pop('LIE_AGENT_FIXTURE_CODEMODE_CALL',None)
        else:
            environment['LIE_AGENT_FIXTURE_CODEMODE_CALL'] = previous_call
