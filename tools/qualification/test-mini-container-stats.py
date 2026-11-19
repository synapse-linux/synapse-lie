# SPDX-License-Identifier: MIT
import unittest
from unittest.mock import Mock

from mini_container_stats import interval, snapshot


CID = "ab" * 32
NAME = "mini-test-cpu"


def inspect(start="first"):
    return {"Id": CID, "Name": "/" + NAME, "Image": "sha256:image",
            "State": {"Running": True, "StartedAt": start}}


def read_stat(rx, cpu=0, read="2026-11-19T12:00:00.100000Z"):
    return {"id": CID, "read": read, "networks": {"eth0": {"rx_bytes": rx, "tx_bytes": 5}},
            "cpu_stats": {"cpu_usage": {"total_usage": cpu}}}


def sample(raw):
    return snapshot(CID, NAME, Mock(side_effect=[inspect(), raw, inspect()]))


class ContainerStatsTest(unittest.TestCase):
    def test_container_identity_before_and_after(self):
        identity_changes = (
            dict(inspect(), Name="/other"),
            dict(inspect(), Id="ab"),
            inspect("second"),
            dict(inspect(), State={"Running": False, "StartedAt": "first"}),
        )
        for changed in identity_changes:
            with self.subTest(inspect=changed), self.assertRaises(ValueError):
                snapshot(CID, NAME, Mock(side_effect=[inspect(), read_stat(1), changed]))
        reader = Mock()
        with self.assertRaises(ValueError):
            snapshot("ab", NAME, reader)
        reader.assert_not_called()
        with self.assertRaises(ValueError):
            sample(dict(read_stat(1), id="wrong"))

    def test_counter_delta(self):
        first = sample(read_stat(100, 3))
        second = sample(read_stat(130, 33, "2026-11-19T12:00:01.200000Z"))
        first["monotonic_ns"] = 0
        second["monotonic_ns"] = 2_000_000_000
        self.assertEqual(interval(first, second), {
            "rx_bytes": 30, "tx_bytes": 0, "cpu_ns": 30, "throttled_ns": None,
            "elapsed_s": 2, "stats_elapsed_s": 1.1,
        })
        with self.assertRaises(ValueError):
            interval(second, first)
        invalid_samples = (
            dict(second, started_at="restart"),
            dict(second, interfaces={}),
            dict(second, cpu_ns=2),
            dict(second, stats_read=first["stats_read"]),
            dict(second, monotonic_ns=0),
            dict(second, interfaces={"eth0": {"rx_bytes": 99, "tx_bytes": 5}}),
        )
        for changed in invalid_samples:
            with self.subTest(sample=changed), self.assertRaises(ValueError):
                interval(first, changed)

    def test_unavailable_and_invalid_counters(self):
        first = sample(dict(read_stat(0), networks=None, cpu_stats={}))
        second = dict(first, stats_read="2026-11-19T12:01:01.100000Z",
                      monotonic_ns=first["monotonic_ns"] + 1)
        values = interval(first, second)
        self.assertTrue(all(values[k] is None for k in ("tx_bytes", "rx_bytes", "cpu_ns", "throttled_ns")))
        for value in (-1, True, 1.5, "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sample(read_stat(value))


if __name__ == "__main__":
    unittest.main()
