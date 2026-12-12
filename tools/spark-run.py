#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Lease/observe an owned Spark build or bounded CUDA operator process group.

The operator dedicated .158 to this worktree. Existing TensorFold is observed,
never signalled. Reference coexistence excludes clean performance evidence.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import time

GPU = 'GPU-3c776c03-84d7-ca7e-5851-643dbf837f3c'
REFERENCE = {}
REFERENCE_CONTAINER = '5917f7e59b320cd4a75ca30a31cc01f49987f3ccc1f59d811e0f65a10bb6660a'
REFERENCE_IMAGE = 'sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a'
REFERENCE_CONFIG = 'a4de4624a2ab3346504c48585a7dff773839b7e9804f07f4fad990922448c2a7'
THERMAL_MONITOR = None  # Explicit dedicated-host profile; defaults stay conservative.
ACPI_100_PROFILE = 'service-acpi-100-gpu-firmware-margin'


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_ticks': int(fields[19]), 'group': int(fields[2]),
                'parent': int(fields[1]), 'state': fields[0]}
    except (FileNotFoundError, ProcessLookupError):
        return None


class OwnedTree:
    """Opt-in profiler descendants, proven by ancestry and pinned with pidfds.

    A new process group/session is not foreign if its live parent is already
    ours. Unknown/reparented processes are never adopted merely by name or UID.
    pidfds retain signal identity after a discovered child changes parents.
    """
    def __init__(self, root):
        self.processes = {}
        self.fds = {}
        if not root or not self.add(root):
            raise RuntimeError('Cannot pin owned process tree root')

    def add(self, process):
        key = (process['pid'], process['start_ticks'])
        if key in self.fds:
            return True
        if len(self.fds) >= 1024:
            raise RuntimeError('Owned process tree exceeds bound')
        try:
            fd = os.pidfd_open(process['pid'])
        except ProcessLookupError:
            return False
        current = identity(process['pid'])
        if not current or current['start_ticks'] != process['start_ticks'] or current['parent'] != process['parent']:
            os.close(fd)
            return False
        self.fds[key] = fd
        self.processes[key] = current
        return True

    def refresh(self):
        snapshot = {}
        for path in Path('/proc').iterdir():
            if path.name.isdecimal():
                process = identity(int(path.name))
                if process:
                    snapshot[process['pid']] = process
        changed = True
        while changed:
            changed = False
            for process in snapshot.values():
                key = (process['pid'], process['start_ticks'])
                parent = snapshot.get(process['parent'])
                if key not in self.fds and parent and (parent['pid'], parent['start_ticks']) in self.fds and process['start_ticks'] >= parent['start_ticks']:
                    changed |= self.add(process)

    def owns(self, process):
        key = (process['pid'], process['start_ticks'])
        if key not in self.fds:
            self.refresh()
        return key in self.fds

    def live(self):
        out = []
        for key, fd in self.fds.items():
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            if not poller.poll(0):
                out.append(key)
        return out

    def stop(self, child):
        self.refresh()
        for sig, seconds in [(signal.SIGTERM, 5), (signal.SIGKILL, 2)]:
            for key in reversed(self.live()):
                try:
                    signal.pidfd_send_signal(self.fds[key], sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + seconds
            while self.live() and time.monotonic() < deadline:
                time.sleep(0.05)
                self.refresh()
            if not self.live():
                break
        if self.live():
            raise RuntimeError('Owned live process tree remains')
        child.wait()
        return [now for p in self.processes.values()
                if (now := identity(p['pid'])) and now['start_ticks'] == p['start_ticks']]

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


def query(argv):
    p = subprocess.run(argv, capture_output=True, text=True, timeout=8)
    if p.returncode:
        error = RuntimeError(f'{argv[0]} observation failed with exit {p.returncode}')
        error.observation_stderr = p.stderr[:4096]
        raise error
    return p.stdout


def reference_processes():
    """Resolve the pinned container's current process after an authorized restart.

    Read-only and fail closed; never adopt a different container/configuration.
    The own lease serializes this observation with our service windows. Later
    GPU samples still reject an unexpected PID/start pair or foreign client.
    """
    raw = query(['docker', 'inspect', REFERENCE_CONTAINER])
    if len(raw) > 1024 * 1024:
        raise RuntimeError('Reference container observation exceeds bound')
    try:
        objects = json.loads(raw)
        if not isinstance(objects, list) or len(objects) != 1:
            raise ValueError('Expected one reference container')
        x = objects[0]
        digest = hashlib.sha256(json.dumps(x['Config'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if x['Id'] != REFERENCE_CONTAINER or x['Image'] != REFERENCE_IMAGE or digest != REFERENCE_CONFIG:
            raise ValueError('Reference container identity/configuration changed')
        state = x['State']
        if type(state['Running']) is not bool or type(state['Pid']) is not int:
            raise ValueError('Invalid reference container state')
        if not state['Running']:
            if state['Pid'] != 0:
                raise ValueError('Stopped reference has a live PID')
            return {}
        if state['Pid'] <= 0:
            raise ValueError('Running reference has no PID')
        process = identity(state['Pid'])
        if not process or process['state'] == 'Z':
            raise ValueError('Reference process disappeared')
        return {process['pid']: process['start_ticks']}
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError('Invalid reference container observation: ' + str(exc)) from exc


def sensors():
    out = []
    for directory in sorted(Path('/sys/class/hwmon').glob('hwmon*')):
        name = (directory / 'name').read_text().strip()
        if name not in ('acpitz', 'nvme', 'k10temp', 'coretemp'):
            continue
        for path in sorted(directory.glob('temp*_input')):
            limit = 85.0
            for suffix in ('max', 'crit'):
                bound = path.with_name(path.name[:-6] + '_' + suffix)
                if bound.exists():
                    value = int(bound.read_text()) / 1000
                    if 30 <= value <= 150:
                        limit = min(limit, value)
            label = path.with_name(path.name[:-6] + '_label')
            out.append({'name': name, 'path': str(path), 'limit_c': limit,
                        'label': label.read_text().strip() if label.exists() else None})
    if not any(s['name'] in ('acpitz', 'k10temp', 'coretemp') for s in out):
        raise RuntimeError('No platform CPU/ACPI thermal observations')
    return THERMAL_MONITOR.configure(out) if THERMAL_MONITOR is not None else out


def observe(thermal, owned_group=None, exclusive_model=False, owned_tree=None):
    gpu = query(['nvidia-smi', '--query-gpu=uuid,temperature.gpu,utilization.gpu', '--format=csv,noheader,nounits'])
    fields = [s.strip() for s in gpu.strip().split(',')]
    if len(fields) != 3 or fields[0] != GPU:
        raise RuntimeError('Unexpected GPU identity/count')
    row = {'time_ns': time.time_ns(), 'gpu_uuid': fields[0], 'gpu_c': float(fields[1]),
           'gpu_utilization': int(fields[2]), 'temperatures': [], 'clients': [], 'violations': []}
    if THERMAL_MONITOR is None:
        if not 0 <= row['gpu_c'] < 85:
            row['violations'].append('GPU thermal limit or invalid reading')
    else:
        THERMAL_MONITOR.observe(row)
    for sensor in thermal:
        value = int(Path(sensor['path']).read_text()) / 1000
        row['temperatures'].append({**sensor, 'value_c': value})
        if not -40 <= value < sensor['limit_c']:
            row['violations'].append('Platform thermal limit or invalid reading')
    clients = query(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'])
    for line in clients.splitlines():
        pid, memory = [s.strip() for s in line.split(',', 1)]
        process = identity(int(pid))
        if process is None:  # Record an exiting observer race, not ownership.
            row['clients'].append({'pid': int(pid), 'exited_during_observation': True})
            continue
        reference = REFERENCE.get(process['pid']) == process['start_ticks']
        own = (owned_tree.owns(process) if owned_tree is not None else
               owned_group is not None and process['group'] == owned_group)
        row['clients'].append({**process, 'memory_mib': memory, 'reference': reference, 'owned': own})
        if reference and exclusive_model:
            row['violations'].append('Reference process present in exclusive model window')
        if not reference and not own:
            row['violations'].append('Unadmitted GPU process observed')
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    row['available_bytes'] = int(mem['MemAvailable'].split()[0]) * 1024
    return row


def sample(log, thermal, owned_group=None, exclusive_model=False, owned_tree=None):
    try:
        row = observe(thermal, owned_group, exclusive_model, owned_tree)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        row = {'time_ns': time.time_ns(), 'violations': [str(exc)], 'observation_failed': True}
    log.write(json.dumps(row) + '\n')
    log.flush()
    if row['violations']:
        raise RuntimeError('; '.join(row['violations']))
    return row


def check_lease(fd, path):
    opened, current = os.fstat(fd), path.lstat()
    if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
        raise RuntimeError('Lease path identity changed or is not a regular file')
    return {'path': str(path), 'device': opened.st_dev, 'inode': opened.st_ino}


def exited(child):
    # WNOWAIT pins the process leader/PGID until all owned group work is retired.
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def members(group):
    out = []
    for path in Path('/proc').iterdir():
        if path.name.isdecimal():
            process = identity(int(path.name))
            if process and process['group'] == group:
                out.append(process)
    return out


def retire(child):
    # Caller has not reaped the child. Its pinned PGID belongs to our new session.
    before = members(child.pid)
    if any(p['state'] != 'Z' for p in before):
        os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while any(p['state'] != 'Z' for p in members(child.pid)) and time.monotonic() < deadline:
            time.sleep(0.05)
        if any(p['state'] != 'Z' for p in members(child.pid)):
            os.killpg(child.pid, signal.SIGKILL)
            deadline = time.monotonic() + 2
            while any(p['state'] != 'Z' for p in members(child.pid)) and time.monotonic() < deadline:
                time.sleep(0.05)
    child.wait()
    # Retain identities for any orphan zombies; no signal after leader reaping.
    remaining = [now for p in before if (now := identity(p['pid'])) and now['start_ticks'] == p['start_ticks']]
    return remaining


def valid_limits(memory_budget_mib, timeout, exclusive_model=False):
    return (1 <= memory_budget_mib <= (131072 if exclusive_model else 8192)
            and 1 <= timeout <= 7200)


def install_thermal_profile(profile, acpi_thermal_factory=None):
    global THERMAL_MONITOR
    if profile == 'conservative':
        return
    if THERMAL_MONITOR is not None:
        raise RuntimeError('Thermal profile is already installed')
    if profile not in ('fan-controller-firmware-margin-v1', ACPI_100_PROFILE):
        raise ValueError('Unknown Spark thermal profile')
    if profile == ACPI_100_PROFILE and acpi_thermal_factory is not None:
        THERMAL_MONITOR = acpi_thermal_factory(query, GPU, 100)
        return
    path = Path(__file__).with_name('spark-serve.py' if profile == ACPI_100_PROFILE else 'spark-thermal.py')
    spec = importlib.util.spec_from_file_location('spark_run_thermal_profile', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load Spark thermal profile')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if profile == ACPI_100_PROFILE:
        THERMAL_MONITOR = module.ServiceThermal(query, GPU, 100)
    else:
        module.install(sys.modules[__name__])


def main(lease_fd=None, acpi_thermal_factory=None):
    """Optional borrowed lease keeps an enclosing service window locked.

    Duplicate the same open-file description; validate/lock it normally and
    close only the duplicate. The caller retains its descriptor through restore.
    This does not authorize service operations or alter ordinary CLI admission.
    """
    global REFERENCE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--memory-budget-mib', required=True, type=int)
    p.add_argument('--exclusive-model', action='store_true',
                   help='Admit a full-model budget only with no reference GPU process; never stops services')
    p.add_argument('--process-tree', action='store_true',
                   help='Track profiler descendants across sessions using proven ancestry and pidfds')
    p.add_argument('--thermal-profile', choices=('conservative', 'fan-controller-firmware-margin-v1', ACPI_100_PROFILE),
                   default='conservative', help='Select an explicitly qualified read-only Spark thermal monitor')
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    argv = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not argv or not valid_limits(args.memory_budget_mib, args.timeout, args.exclusive_model):
        p.error('Expected a bounded memory budget, timeout and command')
    args.root = args.root.resolve()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(args.root):
        p.error('Evidence must be inside the owned root')
    args.output.mkdir(parents=True, exist_ok=False)
    child = None
    tree = None
    lease = None
    code = 125
    reason = None
    stop_signal = None
    started = time.monotonic()
    record = {'argv': argv, 'cwd': os.getcwd(), 'supervisor': identity(os.getpid()), 'started_ns': time.time_ns(),
              'memory_budget_mib': args.memory_budget_mib, 'exclusive_model': args.exclusive_model,
              'process_tree': args.process_tree,
              'thermal_profile': args.thermal_profile,
              'scope': ('Exclusive model window; no reference co-residency; admission estimate, not reservation' if args.exclusive_model else 'Build or bounded CUDA operators; reference coexistence; NOT PERFORMANCE')}
    def interrupt(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with (args.output / 'command.log').open('x') as log, (args.output / 'observations.jsonl').open('x') as telemetry:
        try:
            ssh = os.environ.get('SSH_CONNECTION', '').split()
            if os.uname().machine != 'aarch64' or len(ssh) != 4 or ssh[2] != '192.168.5.158':
                raise RuntimeError('Expected the dedicated .158 SSH/AArch64 host')
            coordination = args.root / 'coordination'
            coordination.mkdir(exist_ok=True)
            lock = coordination / 'gpu.lock'
            lease = (os.dup(lease_fd) if lease_fd is not None else
                     os.open(lock, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            record['lease'] = check_lease(lease, lock)
            REFERENCE = reference_processes()
            record['reference_processes'] = REFERENCE
            install_thermal_profile(args.thermal_profile, acpi_thermal_factory)
            thermal = sensors()
            record['sensors'] = thermal
            first = sample(telemetry, thermal, exclusive_model=args.exclusive_model)
            if first['available_bytes'] < args.memory_budget_mib * 1024**2:
                raise RuntimeError('Declared job memory budget exceeds observed available memory')
            env = dict(os.environ, LC_ALL='C', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            record['child'] = identity(child.pid)
            if args.process_tree:
                tree = OwnedTree(record['child'])
            (args.output / 'start.json').write_text(json.dumps(record, indent=2) + '\n')
            with (coordination / 'runs.jsonl').open('a') as register:
                register.write(json.dumps(dict(record, event='start')) + '\n')
            while not exited(child):
                if stop_signal or time.monotonic() - started > args.timeout:
                    raise RuntimeError('Interrupted' if stop_signal else 'Timeout')
                check_lease(lease, lock)
                if tree is not None:
                    tree.refresh()
                observation = sample(telemetry, thermal, child.pid, args.exclusive_model, tree)
                time.sleep(observation.get('telemetry_interval_s', 1.0))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            reason = str(exc)
        finally:
            remaining = []
            if child is not None:
                try:
                    remaining = tree.stop(child) if tree is not None else retire(child)
                    code = child.returncode
                    if any(p['state'] != 'Z' for p in remaining):
                        raise RuntimeError('Owned live descendants remain')
                    check_lease(lease, lock)
                    sample(telemetry, thermal, exclusive_model=args.exclusive_model)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    reason = reason or str(exc)
            if tree is not None:
                record['owned_processes'] = list(tree.processes.values())
                tree.close()
            result = {**record, 'exit_code': 125 if reason else code,
                      'child_exit_code': child.returncode if child else None,
                      'reason': reason, 'elapsed_s': time.monotonic()-started,
                      'child_absent': child is None or identity(child.pid) is None,
                      'remaining_owned_identities': remaining, 'ended_ns': time.time_ns()}
            (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            if lease is not None:
                if 'lease' in record:
                    with (coordination / 'runs.jsonl').open('a') as register:
                        register.write(json.dumps(dict(result, event='end')) + '\n')
                os.close(lease)
    print(json.dumps(result), flush=True)
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
