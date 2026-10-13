#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Service thermal policy against synthetic firmware data; no GPU work."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('spark_serve', Path(__file__).resolve().parents[1] / 'tools/spark-serve.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ServiceThermalTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        zone = self.root / 'thermal_zone0'
        zone.mkdir()
        (zone / 'type').write_text('acpitz\n')
        (zone / 'trip_point_0_type').write_text('critical\n')
        self.trip = zone / 'trip_point_0_temp'
        self.trip.write_text('104800\n')
        self.gpu = 'GPU-fixture, 75, 23\n'

    def tearDown(self):
        self.temp.cleanup()

    def monitor(self, limit=100):
        return module.ServiceThermal(lambda _: self.gpu, 'GPU-fixture', limit, self.root)

    def test_acpi_guard_and_other_sensor_limits(self):
        sensors = self.monitor().configure([{'name': 'acpitz', 'limit_c': 85},
                                            {'name': 'nvme', 'limit_c': 82.85}])
        self.assertEqual(sensors[0]['limit_c'], 100)
        self.assertAlmostEqual(sensors[0]['firmware_margin_c'], 4.8)
        self.assertEqual(sensors[1]['limit_c'], 82.85)
        with self.assertRaises(RuntimeError):
            self.monitor(101)
        self.trip.write_text('103000\n')
        with self.assertRaises(RuntimeError):
            self.monitor()

    def test_gpu_firmware_headroom_and_trip_change(self):
        monitor = self.monitor()
        row = {'violations': []}
        monitor.observe(row)
        self.assertEqual(row['gpu_thermal_margin_c'], 23)
        self.gpu = 'GPU-fixture, 91, 5\n'
        row = {'violations': []}
        monitor.observe(row)
        self.assertTrue(row['violations'])
        self.trip.write_text('103000\n')
        with self.assertRaises(RuntimeError):
            monitor.observe({'violations': []})


if __name__ == '__main__':
    unittest.main()
