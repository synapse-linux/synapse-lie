#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Frozen operational supervisor for saved binaries of the existing lie-bench."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / 'payload'
OUT = HERE / 'artifacts'
PLAN = HERE / 'plan.json'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def identity(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_ticks': int(fields[19]), 'process_group': int(fields[2])}
    except FileNotFoundError:
        return None


def retired(rows, groups):
    recorded = {v['pid']: v['start_ticks'] for v in rows}
    for path in Path('/proc').glob('[0-9]*'):
        value = identity(int(path.name))
        if value:
            assert recorded.get(value['pid']) != value['start_ticks'], 'Recorded process is live'
            assert value['process_group'] not in groups, 'Recorded process group is live'


def main():
    p = json.loads(PLAN.read_text())
    assert p['schema'] == 'synapse-lie.glm53-saved-bench157-window.v1'
    assert p['host'] == '192.168.5.157' and str(HERE) == p['remote_directory']
    assert sha(__file__) == p['supervisor_sha256']
    assert not OUT.exists(), 'Never overwrite earlier execution'
    OUT.mkdir()
    boot = p['boot_id']
    registry = Path(p['registry'])
    assert sha(p['previous_release']) == p['previous_release_sha256']
    assert sha(p['previous_strong_closure']) == p['previous_strong_closure_sha256']
    for peer in p['peer_ids']:
        declaration = json.loads((HERE / ('peer-' + peer + '.json')).read_text())
        assert declaration['plan_sha256'] == sha(PLAN)
        assert declaration['current_non_use_157'] is True
    assert len(p['peer_ids']) == 4

    def verify_payload():
        assert sha(HERE / 'payload.tar') == p['payload_archive_sha256']
        for name, expected in p['payload_files'].items():
            assert sha(PAYLOAD / name) == expected, name
        for point in p['points']:
            tokens = point['physical_prompt_tokens']
            ids = json.loads((PAYLOAD / f'inputs/{tokens}-physical-ids.json').read_text())
            assert len(ids) == tokens
            assert hashlib.sha256(struct.pack('<' + 'i' * tokens, *ids)).hexdigest() == point['physical_ids_LE_sha256']

    def probe():
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == boot
        owners = sorted(int(v.name) for v in Path('/sys/class/kfd/kfd/proc').iterdir())
        cpu = [int(v.read_text()) / 1000 for d in Path('/sys/class/hwmon').glob('hwmon*')
               if (d / 'name').read_text().strip() == 'k10temp' for v in d.glob('temp*_input')]
        assert cpu and max(cpu) <= p['cpu_limit_celsius'], ('CPU guard', cpu)
        sensors = []
        for d in Path('/sys/class/hwmon').glob('hwmon*'):
            kind = (d / 'name').read_text().strip()
            if kind not in ('nvme', 'amdgpu'):
                continue
            for v in d.glob('temp*_input'):
                value = int(v.read_text()) / 1000
                limit = None
                if kind == 'nvme':
                    limit = p['nvme_limit_celsius']
                    for suffix in ('max', 'crit'):
                        bound = v.with_name(v.name.replace('input', suffix))
                        if bound.exists() and int(bound.read_text()) > 0:
                            limit = min(limit, int(bound.read_text()) / 1000)
                    assert value <= limit, ('NVMe guard', str(v), value, limit)
                sensors.append({'name': kind, 'path': str(v), 'value_c': value, 'limit_c': limit})
        for path, expected in p['model_stats'].items():
            actual = os.stat(path)
            assert {field: getattr(actual, field) for field in expected} == expected, path
        return {'at': now(), 'boot_id': boot, 'kfd_clients': owners, 'cpu_celsius': cpu,
                'other_temperatures': sensors}

    def power(name):
        command = ['/usr/bin/axb35-ctl', 'get', 'all']
        done = subprocess.run(command, capture_output=True, text=True, timeout=20)
        save(OUT / name, {'at': now(), 'command': command, 'exit_code': done.returncode,
                         'stdout': done.stdout, 'stderr': done.stderr, 'read_only': True})
        assert done.returncode == 0
        data = json.loads(done.stdout)
        assert data['apu_power_mode'] == 'performance' and data['tdp_watts'] == 120
        for name in ('fan1', 'fan2', 'fan3'):
            assert data[name]['mode'] == 'curve'
            assert data[name]['rampup_curve'] == '40,50,60,70,82'
            assert data[name]['rampdown_curve'] == '35,45,55,65,78'

    def event(kind, receipt_path, value):
        row = {'event': kind, 'owner': 'synapse-lie-glm53', 'label': p['label'],
               'at': value['at'], 'boot_id': boot, 'receipt': str(receipt_path),
               'receipt_sha256': sha(receipt_path), 'state': value['state']}
        with registry.open('a') as f:
            f.write(json.dumps(row) + '\n')
            f.flush()
            os.fsync(f.fileno())

    held, owned, groups = [], [], []
    try:
        verify_payload()
        fs = subprocess.run(['findmnt', '-n', '-o', 'UUID', '--target', str(HERE)],
                            capture_output=True, text=True, timeout=10)
        assert fs.returncode == 0 and fs.stdout.strip() == p['filesystem_uuid']
        for lease in p['leases']:
            fd = os.open(lease['path'], os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
            held.append(fd)
            st = os.fstat(fd)
            assert (st.st_dev, st.st_ino) == (lease['device'], lease['inode'])
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            st_named = os.stat(lease['path'])
            assert (st_named.st_dev, st_named.st_ino) == (st.st_dev, st.st_ino)
        assert len(held) == 5
        assert sha(registry) == p['previous_registry_sha256']
        last = json.loads(registry.read_text().splitlines()[-1])
        assert last['event'] == 'window_release'
        assert last['receipt_sha256'] == p['previous_release_sha256']
        retired(p['previous_identities'], p['previous_groups'])
        current = probe()
        assert not current['kfd_clients']
        available = next(int(v.split()[1]) * 1024 for v in Path('/proc/meminfo').read_text().splitlines()
                         if v.startswith('MemAvailable:'))
        assert available >= p['minimum_available_memory_bytes']
        save(OUT / 'preflight.json', current | {'MemAvailable_bytes': available})
        power('admission-power.json')
        supervisor = identity(os.getpid())
        save(OUT / 'supervisor.json', supervisor)
        admission = {'at': now(), 'state': 'GLM_SAVED_BENCH_ADMITTED', 'boot_id': boot,
                     'plan_sha256': sha(PLAN), 'supervisor': supervisor, 'gpu_reserved': True}
        save(OUT / 'admission.json', admission)
        event('window_admit', OUT / 'admission.json', admission)
        result = 0
        window_started = time.monotonic()
        # Profiling is disabled explicitly; no driver, clocks, services or files are tuned.
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('ROCPROF', 'ROCP_', 'HSA_TOOLS')) and k != 'LD_PRELOAD'}
        env.update(LC_ALL='C', TZ='UTC')
        for phase in p['phases']:
            verify_payload()
            assert not probe()['kfd_clients']
            name = phase['name']
            directory = OUT / name
            directory.mkdir()
            command = [arg.replace('@PAYLOAD@', str(PAYLOAD)).replace('@OUT@', str(directory))
                       for arg in phase['command']]
            start, reason, peaks = time.monotonic(), None, []
            other_peaks = {}
            with (directory / 'stdout').open('xb') as stdout, (directory / 'stderr').open('xb') as stderr:
                child = subprocess.Popen(command, cwd=PAYLOAD, stdout=stdout, stderr=stderr,
                                         start_new_session=True, env=env)
                ident = identity(child.pid)
                assert ident is not None
                owned.append(ident)
                groups.append(ident['process_group'])
                save(directory / 'child.json', ident)
                try:
                    while child.poll() is None:
                        observed = probe()
                        peaks.extend(observed['cpu_celsius'])
                        for sensor in observed['other_temperatures']:
                            key = sensor['path']
                            other_peaks[key] = max(other_peaks.get(key, sensor['value_c']), sensor['value_c'])
                        assert all(pid == child.pid and phase['gpu'] for pid in observed['kfd_clients'])
                        assert time.monotonic() - start <= phase['timeout_seconds']
                        assert time.monotonic() - window_started <= p['whole_window_seconds']
                        time.sleep(0.2)
                except BaseException as exc:
                    reason = repr(exc)
                    if child.poll() is None:
                        assert identity(child.pid) == ident
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            assert identity(child.pid) == ident
                            os.killpg(child.pid, signal.SIGKILL)
                rc = child.wait()
            if not rc and not reason and 'validate_tokens' in phase:
                try:
                    count = phase['validate_tokens']
                    tokenized = json.loads((directory / 'stdout').read_text())
                    assert tokenized['model_forward'] is False
                    assert tokenized['tokens'] == json.loads(
                        (PAYLOAD / f'inputs/{count}-physical-ids.json').read_text())
                    assert bytes.fromhex(tokenized['decoded_hex']) == (
                        PAYLOAD / f'inputs/{count}-rendered.txt').read_bytes()
                except (AssertionError, KeyError, ValueError) as exc:
                    reason = 'Tokenization validation: ' + repr(exc)
            save(directory / 'command.json', {'at': now(), 'command': command, 'exit_code': rc,
                 'guard_reason': reason, 'gpu_run': phase['gpu'], 'instrumented': False,
                 'elapsed_seconds': time.monotonic() - start,
                 'other_peak_C_by_sensor': other_peaks,
                 'cpu_peak_celsius': max(peaks) if peaks else None})
            until = time.monotonic() + 3
            while probe()['kfd_clients'] and time.monotonic() < until:
                assert probe()['kfd_clients'] == [child.pid] and identity(child.pid) is None
                time.sleep(0.1)
            assert not probe()['kfd_clients']
            retired(owned, groups)
            if rc or reason:
                result = 1
                break
        save(OUT / 'postflight.json', probe())
        power('release-power.json')
        verify_payload()
        retired(p['previous_identities'] + owned, p['previous_groups'] + groups)
        collection = {'at': now(), 'artifacts': {str(f.relative_to(OUT)): sha(f)
                      for f in sorted(OUT.rglob('*')) if f.is_file()}}
        save(OUT / 'collection.json', collection)
        for name, expected in collection['artifacts'].items():
            assert sha(OUT / name) == expected
        release = {'at': now(), 'state': 'GLM_SAVED_BENCH_RELEASED', 'boot_id': boot,
                   'plan_sha256': sha(PLAN), 'collection_sha256': sha(OUT / 'collection.json'),
                   'actual_runner_exit_code': result, 'gpu_reserved': False,
                   'retired_owned_identities': [supervisor, *owned],
                   'retired_owned_groups': sorted(set([supervisor['process_group'], *groups])),
                   'model_stats': p['model_stats'], 'model_stats_unchanged': True,
                   'leases': p['leases'], 'remote_cleanup': False}
        save(OUT / 'release.json', release)
        event('window_release', OUT / 'release.json', release)
        print(json.dumps({'release': str(OUT / 'release.json'), 'sha256': sha(OUT / 'release.json'),
                          'exit_code': result}), flush=True)
        return result
    finally:
        for fd in reversed(held):
            os.close(fd)


if __name__ == '__main__':
    sys.exit(main())
