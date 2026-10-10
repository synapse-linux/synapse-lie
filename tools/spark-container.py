# SPDX-License-Identifier: MIT
"""Bounded, explicitly owned container jobs in the existing dedicated Spark lease."""
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import time

IMAGE = 'sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a'


def run(root, source, output, argv, *, mounts, env, gpu=False, budget_mib=4096, timeout=1800, lease_fd=None,
        thermal_profile='conservative'):
    root, source, output = [Path(p).resolve(strict=True) for p in (root, source, output)]
    if not source.is_relative_to(root) or not output.is_relative_to(root) or not argv:
        raise ValueError('Expected owned source/evidence paths and a command')
    spec = importlib.util.spec_from_file_location('container_spark_runner', source / 'tools/spark-run.py')
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    lock = root / 'coordination/gpu.lock'
    lease = os.dup(lease_fd) if lease_fd is not None else os.open(lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    record = {'supervisor': observer.identity(os.getpid()), 'started_ns': time.time_ns(),
              'argv': argv, 'image': IMAGE, 'gpu': gpu, 'memory_budget_mib': budget_mib,
              'environment': env, 'mounts': mounts, 'thermal_profile': thermal_profile,
              'exit_code': 125, 'errors': []}
    container = None
    tree = None
    interrupted = []
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    for sig in old:
        signal.signal(sig, lambda s, _: interrupted.append(s))
    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2) + '\n')
    def inspect():
        d = json.loads(subprocess.check_output(['docker', 'inspect', container], timeout=10))[0]
        if d['Id'] != container or d['Image'] != IMAGE or d['Config']['Labels'].get('org.synapse.lie.job') != str(output):
            raise RuntimeError('Owned container identity changed')
        return d
    try:
        connection = os.environ.get('SSH_CONNECTION', '').split()
        if os.uname().machine != 'aarch64' or len(connection) != 4 or connection[2] != '192.168.5.158':
            raise RuntimeError('Expected dedicated .158 AArch64 SSH host')
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record['lease'] = observer.check_lease(lease, lock)
        observer.REFERENCE = observer.reference_processes()
        if thermal_profile == 'fan-controller-firmware-margin-v1':
            spec = importlib.util.spec_from_file_location('owned_fan_thermal', source / 'tools/spark-thermal.py')
            monitor = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(monitor)
            monitor.install(observer)
        elif thermal_profile != 'conservative':
            raise RuntimeError('Unknown thermal profile')
        thermal = observer.sensors()
        with (output / 'observations.jsonl').open('x') as telemetry:
            first = observer.sample(telemetry, thermal, exclusive_model=gpu)
            if first['available_bytes'] < budget_mib * 1024**2:
                raise RuntimeError('Job estimate exceeds available memory')
            command = ['docker', 'create', '--network', 'none', '--label', 'org.synapse.lie.job=' + str(output)]
            if gpu:
                command += ['--gpus', 'all', '--shm-size', '2g']
            for host, guest, writable in mounts:
                hp = Path(host).resolve(strict=True)
                if writable and not hp.is_relative_to(root):
                    raise RuntimeError('Writable container mount is outside LIE')
                command += ['--mount', 'type=bind,src=' + str(hp) + ',dst=' + guest + ('' if writable else ',readonly')]
            for key, value in sorted(env.items()):
                command += ['--env', key + '=' + value]
            command += ['--entrypoint', argv[0], IMAGE] + argv[1:]
            container = subprocess.check_output(command, text=True, timeout=30).strip()
            if len(container) != 64 or any(c not in '0123456789abcdef' for c in container):
                raise RuntimeError('Invalid created container identity')
            record['container'] = container
            save('start.json', record)
            subprocess.run(['docker', 'start', container], check=True, capture_output=True, timeout=30)
            started = time.monotonic()
            while True:
                d = inspect()
                if not d['State']['Running']:
                    record['exit_code'] = d['State']['ExitCode']
                    record['state_after'] = d['State']
                    break
                if tree is None:
                    identity = observer.identity(d['State']['Pid'])
                    if not identity:
                        raise RuntimeError('Owned container init disappeared')
                    record['child'] = identity
                    tree = observer.OwnedTree(identity)
                    save('start.json', record)
                tree.refresh()
                observer.check_lease(lease, lock)
                observation = observer.sample(telemetry, thermal, exclusive_model=gpu, owned_tree=tree)
                if interrupted or time.monotonic() - started > timeout:
                    raise RuntimeError('Interrupted' if interrupted else 'Timeout')
                time.sleep(observation.get('telemetry_interval_s', 1.0))
    except BaseException as exc:
        record['errors'].append({'type': type(exc).__name__, 'message': str(exc)})
        record['exit_code'] = 125
    finally:
        if container:
            try:
                d = inspect()
                if d['State']['Running']:
                    subprocess.run(['docker', 'stop', '--time', '20', container], check=True, capture_output=True, timeout=35)
                d = inspect()
                if d['State']['Running']:
                    raise RuntimeError('Owned container remains active')
                logs = subprocess.run(['docker', 'logs', container], capture_output=True, timeout=15)
                (output / 'command.log').write_bytes(logs.stdout + logs.stderr)
                record['container_exit_code'] = d['State']['ExitCode']
                if tree:
                    record['owned_processes'] = list(tree.processes.values())
                    if tree.live():
                        raise RuntimeError('Recorded owned container processes remain live')
                subprocess.run(['docker', 'rm', container], check=True, capture_output=True, timeout=30)
                record['container_removed'] = True
            except BaseException as exc:
                record['errors'].append({'type': type(exc).__name__, 'message': str(exc)})
                record['exit_code'] = 125
        if tree:
            tree.close()
        record['ended_ns'] = time.time_ns()
        record['signals'] = interrupted
        save('result.json', record)
        if 'lease' in record:
            with (root / 'coordination/runs.jsonl').open('a') as register:
                register.write(json.dumps(dict(record, event='container-end')) + '\n')
        os.close(lease)
        for sig, handler in old.items():
            signal.signal(sig, handler)
    return record['exit_code']
