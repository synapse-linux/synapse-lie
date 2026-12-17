# SPDX-License-Identifier: MIT
"""Check both sides of the reader and graph observer limits without a GPU."""
from pathlib import Path
import unittest

import generate


class Capacity(unittest.TestCase):
    def test_limit_covers_every_increment(self):
        source = (Path(__file__).resolve().parents[4]/"src/row_reader.c").read_bytes()
        for count, tickets, calls in ((4, 516, 512), (10, 1290, 1280)):
            with self.subTest(frontiers=count):
                reader = generate.reader(source, count)
                self.assertIn(f"walk_ticket tickets[{tickets}]", reader)
                self.assertIn(f"PAGE_TICKETS = {tickets}", reader)
                owner = generate.owner(count)
                self.assertIn(f"decode samples[{calls}]", owner)
                self.assertIn(f"result executions[{calls}]", owner)
                self.assertIn(f"k < {count}*(CALLS+1)", generate.fixture(count))

    def test_default_and_unqualified_sizes(self):
        self.assertEqual(generate.owner(), generate.owner(4))
        for count in (0, 1, 5, 9, 11, 128):
            with self.assertRaises(ValueError):
                generate.capacity(count)
