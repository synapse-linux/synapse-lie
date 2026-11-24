# SPDX-License-Identifier: MIT
import unittest

from kfd_retirement import wait_for_reaped_client


class RetirementTest(unittest.TestCase):
    def replay(self, observations, pid_exists=False):
        self.elapsed = 0.0
        def wait(seconds):
            self.elapsed += seconds
        seen = iter(observations)
        wait_for_reaped_client(42, clients=lambda: next(seen), process_exists=lambda _: pid_exists,
                               clock=lambda: self.elapsed, sleep=wait)

    def test_immediately_empty(self):
        self.replay([set()])
        self.assertEqual(self.elapsed, 0)

    def test_only_exit_registration_drains(self):
        self.replay([{42}, {42}, set()])
        self.assertAlmostEqual(self.elapsed, 0.2)

    def test_foreign_client_including_after_drain_begins(self):
        for samples, elapsed in [([{17}], 0), ([{42, 17}], 0), ([{42}, {17}], 0.1)]:
            with self.subTest(samples=samples), self.assertRaises(RuntimeError):
                self.replay(samples)
            self.assertEqual(self.elapsed, elapsed)

    def test_reused_pid(self):
        with self.assertRaises(RuntimeError):
            self.replay([{42}], pid_exists=True)
        self.assertEqual(self.elapsed, 0)

    def test_owned_entry_deadline(self):
        with self.assertRaises(TimeoutError):
            self.replay([{42}] * 105)
        self.assertAlmostEqual(self.elapsed, 10)

    def test_read_failure_aborts(self):
        def broken():
            raise PermissionError("KFD unavailable")
        with self.assertRaises(PermissionError):
            wait_for_reaped_client(42, clients=broken)


if __name__ == "__main__":
    unittest.main()
