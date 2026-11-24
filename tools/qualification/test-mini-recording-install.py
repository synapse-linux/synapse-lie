# SPDX-License-Identifier: MIT
import unittest
from unittest.mock import Mock

from mini_recording_install import INSTALL, installer_snapshot


CID, EXEC = "01" * 32, "ab" * 32


def state(**changes):
    return dict({"ID": EXEC, "ContainerID": CID, "Pid": 77, "Running": True,
                 "ExitCode": 0, "ProcessConfig": {"entrypoint": "bash", "arguments": ["-c", INSTALL]}}, **changes)


def top(root, *family):
    return {"Titles": ["PID", "PPID", "STAT", "COMMAND", "COMMAND"], "Processes": [
        ["77", "1", "S", *root], *family,
        ["133", "1", "R", "apt-get", "apt-get update"],
    ]}


class RecordingInstallTests(unittest.TestCase):
    def test_shell_and_exec_replacement(self):
        first = top(("bash", "bash -c " + INSTALL),
                    ["80", "77", "S", "apt-get", "apt-get update"],
                    ["81", "80", "S", "http", "/usr/lib/apt/methods/http"])
        last = top(("apt-get", "apt-get install -y tmux asciinema"),
                   ["92", "77", "R", "dpkg", "dpkg --unpack"])
        for table, wanted in ((first, {"installer_shell": 1, "apt_update": 1, "apt_http": 1}),
                              (last, {"apt_install": 1, "dpkg": 1})):
            reader = Mock(side_effect=[state(), table, state()])
            self.assertEqual(installer_snapshot(CID, EXEC, reader), {"state": "running", "roles": wanted})
            self.assertEqual(reader.call_args_list[0].args, ("/exec/" + EXEC + "/json",))

    def test_exit_during_sample_and_missing_root(self):
        table = top(("bash", "bash -c " + INSTALL))
        ended = state(Running=False, ExitCode=137)
        for responses in ([ended], [state(), table, ended]):
            self.assertEqual(installer_snapshot(CID, EXEC, Mock(side_effect=responses)),
                             {"state": "not_running", "docker_exit_code": 137})
        table["Processes"].pop(0)
        self.assertEqual(installer_snapshot(CID, EXEC, Mock(side_effect=[state(), table, state()])),
                         {"state": "sample_gap"})

    def test_reject_changed_or_unrelated_identity(self):
        table = top(("bash", "bash -c " + INSTALL))
        other_command = {"entrypoint": "bash", "arguments": ["-c", INSTALL + " && true"]}
        for responses in ([state(ContainerID=EXEC)], [state(ID=CID)], [state(ProcessConfig=other_command)],
                          [state(Pid=0)], [state(), table, state(Pid=78)], [state(), table, state(ContainerID=EXEC)]):
            with self.subTest(responses=responses), self.assertRaises(ValueError):
                installer_snapshot(CID, EXEC, Mock(side_effect=responses))
        reader = Mock()
        with self.assertRaises(ValueError):
            installer_snapshot(CID[:12], EXEC, reader)
        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
