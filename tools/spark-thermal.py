# SPDX-License-Identifier: MIT
"""Read-only, explicitly selected dedicated Spark fan/firmware telemetry."""
import math
from pathlib import Path
import re
import time

PROFILE = 'fan-controller-firmware-margin-v1'
ACPI_MARGIN_C = 10.0
ACPI_GUARD_C = 95.0
GPU_MARGIN_C = 5.0


def parse_status(text):
    match = re.fullmatch(r'state=(\d{1,2})/12 hottest=(-?\d+(?:\.\d+)?)C\s*', text)
    if not match:
        raise RuntimeError('Invalid dgx-fan-control status')
    level, hottest = int(match[1]), float(match[2])
    if not 0 <= level <= 12 or not math.isfinite(hottest) or not -40 <= hottest <= 150:
        raise RuntimeError('Invalid fan level/temperature')
    return {'level': level, 'maximum': 12, 'hottest_c': hottest, 'full_speed': level == 12}


class Monitor:
    def __init__(self, query, gpu, thermal_root=Path('/sys/class/thermal')):
        self.query, self.gpu = query, gpu
        self.fan_read_recoveries = []
        self.trips = {}
        for directory in sorted(thermal_root.glob('thermal_zone*')):
            if (directory / 'type').read_text().strip() != 'acpitz':
                continue
            critical = []
            for kind in sorted(directory.glob('trip_point_*_type')):
                if kind.read_text().strip() == 'critical':
                    path = kind.with_name(kind.name[:-5] + '_temp')
                    value = int(path.read_text()) / 1000
                    if not 70 <= value <= 130:
                        raise RuntimeError('Invalid ACPI critical trip')
                    critical.append(value)
                    self.trips[path] = value
            if not critical:
                raise RuntimeError('ACPI zone has no exposed critical trip')
        if not self.trips:
            raise RuntimeError('No ACPI firmware thermal trips')
        self.acpi_limit = min(ACPI_GUARD_C, min(self.trips.values()) - ACPI_MARGIN_C)
        self.fan()  # Fail before any model job when the selected controller is unavailable.

    def fan(self):
        if self.query(['systemctl', 'is-active', 'dgx-fan-control.service']).strip() != 'active':
            raise RuntimeError('Fan controller is not active')
        failures = []
        for attempt in range(3):
            try:
                text = self.query(['dgx-fan-control', 'status'])
            except RuntimeError as error:
                diagnostic = getattr(error, 'observation_stderr', '')
                retryable = any(message in diagnostic for message in (
                    'Device or resource busy', 'Resource temporarily unavailable', 'Interrupted system call'))
                if not retryable or attempt == 2:
                    raise RuntimeError(str(error)+'; '+diagnostic.strip()) from error
                failures.append({'attempt':attempt+1,'error':str(error),'stderr':diagnostic})
                time.sleep(.05)
                if self.query(['systemctl', 'is-active', 'dgx-fan-control.service']).strip() != 'active':
                    raise RuntimeError('Fan controller became inactive during status observation')
                continue
            fan = parse_status(text)  # Invalid data is never retried or reused.
            if failures:
                self.fan_read_recoveries.append({'failures':failures,'fresh_status':text.strip()})
            return fan
        raise AssertionError('Unreachable fan observation state')

    def configure(self, sensors):
        result = []
        for sensor in sensors:
            item = dict(sensor)
            if item['name'] == 'acpitz':
                item.update(limit_c=self.acpi_limit, policy=PROFILE,
                            firmware_critical_c=min(self.trips.values()), firmware_margin_c=ACPI_MARGIN_C)
            result.append(item)
        return result

    def observe(self, row):
        for path, value in self.trips.items():
            if int(path.read_text()) / 1000 != value:
                raise RuntimeError('ACPI firmware trip changed during job')
        fan = self.fan()
        fields = [x.strip() for x in self.query([
            'nvidia-smi', '--query-gpu=uuid,temperature.gpu,temperature.gpu.tlimit',
            '--format=csv,noheader,nounits']).strip().split(',')]
        if len(fields) != 3 or fields[0] != self.gpu:
            raise RuntimeError('Unexpected thermal GPU identity/count')
        current, margin = float(fields[1]), float(fields[2])
        if not math.isfinite(current) or not math.isfinite(margin) or not 0 <= current <= 150 or not -128 <= margin <= 128:
            raise RuntimeError('Invalid GPU thermal telemetry')
        row.update(thermal_policy=PROFILE, fan=fan, gpu_thermal_sample_c=current,
                   gpu_thermal_margin_c=margin, gpu_thermal_guard_margin_c=GPU_MARGIN_C,
                   fan_read_recoveries=list(self.fan_read_recoveries),
                   telemetry_interval_s=.5 if fan['full_speed'] else 1.0)
        if not math.isfinite(row['gpu_c']) or not 0 <= row['gpu_c'] <= 150 or margin <= GPU_MARGIN_C:
            row['violations'].append('GPU firmware thermal margin reached or invalid reading')


def install(observer):
    if getattr(observer, 'THERMAL_MONITOR', None) is not None:
        raise RuntimeError('Thermal profile is already installed')
    observer.THERMAL_MONITOR = Monitor(observer.query, observer.GPU)
