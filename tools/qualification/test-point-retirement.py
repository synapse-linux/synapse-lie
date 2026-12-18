# SPDX-License-Identifier: MIT
"""Synthetic Point shutdown controls. No model or device access."""
import unittest
from point_retirement import confirm_point_exit


class Retirement(unittest.TestCase):
    def setUp(self):
        self.pid, self.start, self.cid = 10, 99, "a"*64
        self.proc = dict(pid=10, start_ticks=99, devices=["/dev/kfd"],
                         cgroup="0::/system.slice/docker-" + self.cid + ".scope\n")
        self.before = dict(kernel_kfd=[10], kfd=[self.proc], dri=[self.proc])
        self.split = dict(kernel_kfd=[10], kfd=[], dri=[])
        self.state = dict(Status="exited", Running=False, Pid=0, ExitCode=0,
                          OOMKilled=False, Error="", Restarting=False, Dead=False)
        self.clear = dict(kernel_kfd=[], kfd=[], dri=[], temperatures=[])
        self.live = [False, False]

    def attempt(self):
        def inspect(cid):
            self.assertEqual(cid, self.cid)
            return self.state

        return confirm_point_exit(self.before, self.split, self.pid, self.start, self.cid,
                                  inspect, lambda _: self.live.pop(0), lambda: self.clear)

    def test_retired(self):
        self.assertIs(self.attempt(), self.clear)
        self.assertEqual(self.live, [])

    def test_wrong_owner(self):
        for key, value in (("pid", 9), ("start_ticks", 101), ("cgroup", "alien"),
                           ("devices", ["/dev/dri/renderD128"])):
            self.setUp()
            self.proc[key] = value
            self.assertIsNone(self.attempt())

    def test_reject_foreign_or_unresolved(self):
        for row in ("split", "clear"):
            for key, items in (("kernel_kfd", [10, 11]), ("dri", [11]), ("kfd", [11])):
                self.setUp()
                getattr(self, row)[key] = items
                self.assertIsNone(self.attempt())

    def test_still_present_or_reused(self):
        for live in ([True], [False, True]):
            self.live = live
            self.assertIsNone(self.attempt())

    def test_abnormal_exit(self):
        for key, value in (("Status", "running"), ("Running", True), ("Pid", 10),
                           ("ExitCode", 1), ("OOMKilled", True), ("Error", "failed"),
                           ("Restarting", True), ("Dead", True)):
            self.setUp()
            self.state[key] = value
            self.assertIsNone(self.attempt())

    def test_hot(self):
        self.clear["temperatures"] = [dict(value_c=100, limit_c=100)]
        self.assertIsNone(self.attempt())


if __name__ == "__main__":
    unittest.main()
