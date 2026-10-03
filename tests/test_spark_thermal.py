#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fake firmware/controller readings only: no GPU or host changes."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('fan_thermal', Path(__file__).resolve().parents[1] / 'tools/spark-thermal.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Thermal(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        zone = self.root / 'thermal_zone0'
        zone.mkdir()
        (zone / 'type').write_text('acpitz\n')
        (zone / 'trip_point_0_type').write_text('critical\n')
        self.trip = zone / 'trip_point_0_temp'
        self.trip.write_text('104800\n')
        self.status, self.service, self.gpu = 'state=3/12 hottest=47.8C\n', 'active\n', 'GPU-fixture, 73, 23\n'
    def tearDown(self):
        self.temp.cleanup()
    def query(self, argv):
        return self.status if argv[0] == 'dgx-fan-control' else self.service if argv[0] == 'systemctl' else self.gpu
    def monitor(self):
        return module.Monitor(self.query, 'GPU-fixture', self.root)
    def test_sensor_limits(self):
        readings = self.monitor().configure([{'name': 'acpitz', 'limit_c': 85}, {'name': 'nvme', 'limit_c': 82.85}])
        self.assertEqual(readings[0]['limit_c'], 94.8)
        self.assertEqual(readings[1]['limit_c'], 82.85)
        self.trip.write_text('100000\n')
        self.assertEqual(self.monitor().acpi_limit, 90)
    def test_full_speed_is_monitoring_not_failure(self):
        self.status = 'state=12/12 hottest=87.4C\n'
        row = {'gpu_c': 85, 'violations': []}
        self.monitor().observe(row)
        self.assertTrue(row['fan']['full_speed'])
        self.assertEqual(row['telemetry_interval_s'], .5)
        self.assertFalse(row['violations'])
    def test_margin_stop(self):
        for value in ['5', '0', '-2']:
            self.gpu = 'GPU-fixture, 91, ' + value
            row = {'gpu_c': 91, 'violations': []}
            self.monitor().observe(row)
            self.assertTrue(row['violations'])
    def test_bad_status(self):
        for value in ['state=13/12 hottest=50C', 'state=12/13 hottest=50C', 'state=4/12 hottest=nanC',
                      'state=4/12 hottest=151C', 'state=4/12 hottest=50C extra', '']:
            with self.assertRaises(RuntimeError):
                module.parse_status(value)
    def test_bad_gpu(self):
        for value in ['foreign, 73, 23', 'GPU-fixture, 73, nan', 'GPU-fixture, 73, N/A', 'GPU-fixture, 73, 23\nother, 44, 52']:
            self.gpu = value
            with self.assertRaises((RuntimeError, ValueError)):
                self.monitor().observe({'gpu_c': 73, 'violations': []})
    def test_missing_service_or_firmware(self):
        self.service = 'inactive'
        with self.assertRaises(RuntimeError):
            self.monitor()
        self.service = 'active'
        self.trip.unlink()
        with self.assertRaises(FileNotFoundError):
            self.monitor()
    def test_firmware_changes(self):
        monitor = self.monitor()
        self.trip.write_text('99000')
        with self.assertRaises(RuntimeError):
            monitor.observe({'gpu_c': 73, 'violations': []})


if __name__ == '__main__':
    unittest.main()
