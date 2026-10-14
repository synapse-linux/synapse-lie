#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Supervise one explicitly admitted LIE service; never adopt foreign GPU work."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


class ServiceThermal:
    """Service-only ACPI guard with firmware GPU headroom, read-only telemetry."""

    def __init__(self, query, gpu_uuid, acpi_limit_c, thermal_root=Path('/sys/class/thermal')):
        if type(acpi_limit_c) not in (int, float) or not math.isfinite(acpi_limit_c) or acpi_limit_c != 100:
            raise RuntimeError('The admitted service ACPI guard must be 100 C')
        self.query, self.gpu_uuid, self.acpi_limit_c = query, gpu_uuid, float(acpi_limit_c)
        self.trips = {}
        for directory in sorted(thermal_root.glob('thermal_zone*')):
            if (directory / 'type').read_text().strip() != 'acpitz':
                continue
            critical = []
            for kind in sorted(directory.glob('trip_point_*_type')):
                if kind.read_text().strip() == 'critical':
                    path = kind.with_name(kind.name[:-5] + '_temp')
                    value = int(path.read_text()) / 1000
                    critical.append(value)
                    self.trips[path] = value
            if not critical:
                raise RuntimeError('ACPI zone has no firmware critical trip')
        if not self.trips or min(self.trips.values()) - self.acpi_limit_c < 4:
            raise RuntimeError('ACPI guard needs at least 4 C below firmware critical trip')

    def configure(self, sensors):
        out = []
        for sensor in sensors:
            item = dict(sensor)
            if item['name'] == 'acpitz':
                item.update(limit_c=self.acpi_limit_c, firmware_critical_c=min(self.trips.values()),
                            firmware_margin_c=min(self.trips.values())-self.acpi_limit_c,
                            policy='service-acpi-100-gpu-firmware-margin')
            out.append(item)
        return out

    def observe(self, row):
        for path, value in self.trips.items():
            if int(path.read_text()) / 1000 != value:
                raise RuntimeError('ACPI firmware trip changed during service')
        fields = [s.strip() for s in self.query([
            'nvidia-smi', '--query-gpu=uuid,temperature.gpu,temperature.gpu.tlimit',
            '--format=csv,noheader,nounits']).strip().split(',')]
        if len(fields) != 3 or fields[0] != self.gpu_uuid:
            raise RuntimeError('Unexpected GPU thermal identity/count')
        current, margin = float(fields[1]), float(fields[2])
        if not math.isfinite(current) or not math.isfinite(margin):
            raise RuntimeError('Invalid GPU thermal telemetry')
        row.update(thermal_policy='service-acpi-100-gpu-firmware-margin',
                   gpu_thermal_sample_c=current, gpu_thermal_margin_c=margin,
                   gpu_thermal_guard_margin_c=5.0)
        if not 0 <= current <= 150 or margin <= 5:
            row['violations'].append('GPU firmware thermal margin reached or invalid reading')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path)
    parser.add_argument('sha256')
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise RuntimeError('Service plan hash mismatch')
    plan = json.loads(raw)
    root = args.plan.resolve().parent
    spec = importlib.util.spec_from_file_location('spark_observer', root / 'spark-run.py')
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    observer.GPU = plan['gpu_uuid']
    observer.REFERENCE = {}
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != plan['boot_id']:
        raise RuntimeError('Service plan belongs to a different boot; fresh admission required')
    for relative, digest in plan['files'].items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise RuntimeError('Artifact escapes the service release')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Service artifact hash mismatch: ' + relative)
    if 'acpi_limit_c' in plan:
        observer.THERMAL_MONITOR = ServiceThermal(observer.query, observer.GPU,
                                                 plan['acpi_limit_c'])
    model = Path(plan['model'])
    def model_stat():
        s = model.stat()
        return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    if model_stat() != plan['model_stat']:
        raise RuntimeError('Original model metadata changed')
    lease_path = Path(plan['lease'])
    fd = os.open(lease_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    child = tree = None
    stopped = []
    result = {'plan_sha256': args.sha256, 'started_ns': time.time_ns(),
              'future_grant': False, 'exit_code': 125}
    run = root / 'runs' / str(result['started_ns'])
    run.mkdir(parents=True, exist_ok=False)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda sig, frame: stopped.append(sig))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lease = observer.check_lease(fd, lease_path)
        if [lease['device'], lease['inode']] != plan['lease_dev_inode']:
            raise RuntimeError('Service lease identity changed')
        result['lease'] = lease
        for host, port in plan['ports']:
            with socket.socket() as probe:
                probe.bind((host, port))
        thermal = observer.sensors()
        with (run / 'observations.jsonl').open('x') as log:
            observer.sample(log, thermal, exclusive_model=True)
            env = os.environ.copy()
            env['LD_LIBRARY_PATH'] = str(root / 'lib') + ':/usr/local/cuda/lib64'
            env['LC_ALL'] = 'C'
            child = subprocess.Popen([str(root / 'bin/synapse-lie-server'), *plan['arguments']],
                                     env=env, start_new_session=True, pass_fds=(fd,))
            identity = observer.identity(child.pid)
            tree = observer.OwnedTree(identity)
            result['child'] = identity
            (run / 'admission.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({'event': 'service-start', 'pid': child.pid, 'run': str(run)}), flush=True)
            while not observer.exited(child) and not stopped:
                observer.check_lease(fd, lease_path)
                tree.refresh()
                observer.sample(log, thermal, exclusive_model=True, owned_tree=tree)
                time.sleep(2)
    except BaseException as error:
        result['error'] = str(error)
        print(json.dumps({'event': 'service-failed', 'error': str(error)}), flush=True)
    finally:
        try:
            if tree:
                tree.stop(child)
                result['owned_processes'] = list(tree.processes.values())
                result['owned_remaining'] = tree.live()
            elif child and not observer.exited(child):
                # Popen's unreaped child still pins its PID if tree creation failed.
                child.terminate()
            if child:
                result['server_exit'] = child.wait(timeout=30)
                result['exit_code'] = 0 if stopped and not result.get('error') else result['server_exit']
                if result.get('error') and result['exit_code'] == 0:
                    result['exit_code'] = 125
            result['model_after'] = model_stat()
            result['model_unchanged'] = result['model_after'] == plan['model_stat']
            if not result['model_unchanged']:
                result['exit_code'] = 125
        finally:
            remaining = tree.live() if tree else ([child.pid] if child and child.poll() is None else [])
            result['owned_remaining'] = remaining
            if tree:
                tree.close()
            os.close(fd)
            # The server inherits this same locked description. A parent
            # failure cannot falsely release admission while its child lives.
            result['lease_released'] = not remaining
            if remaining:
                result['exit_code'] = 125
            result['ended_ns'] = time.time_ns()
            (run / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
