#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Focused owned-child KFD retirement checks for profiler subprocesses."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "tools/glm53-incremental-core16k-window.py"
SPEC = importlib.util.spec_from_file_location("glm53_window", SOURCE)
WINDOW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WINDOW)


class KfdGroupTest(unittest.TestCase):
    def test_nested_profiler_client_retires(self):
        states = iter([{"kfd": [201]}, {"kfd": []}])
        with patch.object(WINDOW, "state", side_effect=lambda guard: next(states)), \
             patch.object(WINDOW, "own_group_members",
                          return_value=[{"pid": 201, "pgrp": 100}]), \
             patch.object(WINDOW.time, "sleep", return_value=None):
            self.assertEqual([row["kfd"] for row in
                              WINDOW.drain_owned_kfd(100)], [[201], []])

    def test_foreign_gpu_client_is_rejected(self):
        with patch.object(WINDOW, "state", return_value={"kfd": [999]}), \
             patch.object(WINDOW, "own_group_members",
                          return_value=[{"pid": 201, "pgrp": 100}]):
            with self.assertRaisesRegex(RuntimeError, "foreign KFD client"):
                WINDOW.drain_owned_kfd(100)

    def test_empty_kfd_returns(self):
        with patch.object(WINDOW, "state", return_value={"kfd": []}), \
             patch.object(WINDOW, "own_group_members") as members:
            self.assertEqual(len(WINDOW.drain_owned_kfd(100)), 1)
            members.assert_not_called()


if __name__ == "__main__":
    unittest.main()
