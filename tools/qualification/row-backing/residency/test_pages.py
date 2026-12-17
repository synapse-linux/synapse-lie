# SPDX-License-Identifier: MIT
import unittest

from check_pages import result


class ContextObservation(unittest.TestCase):
    def test_driver_and_boundary_contract(self):
        unsupported = dict(device=0, runtime=1, driver=1, supported=0,
                           granularity=0, reserved=0, mapped=0, launches=0, copy_bytes=0)
        mapped = dict(unsupported, supported=1, granularity=4096, reserved=1 << 28,
                      mapped=8192, launches=2, copy_bytes=64)
        self.assertEqual(result(unsupported), "unsupported")
        self.assertEqual(result(mapped), "exact")
        for change in (dict(launches=1), dict(mapped=4096), dict(reserved=8192),
                       dict(device=1), dict(runtime=0), dict(driver=0), dict(supported=0),
                       dict(copy_bytes=32), dict(granularity=0), dict(supported=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                result(mapped | change)
        with self.assertRaises(ValueError):
            result(unsupported | dict(launches=1))
