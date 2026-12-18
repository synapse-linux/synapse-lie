# SPDX-License-Identifier: MIT
import unittest

from startup.check import stages
from startup.generate import indices


class StartupStages(unittest.TestCase):
    def setUp(self):
        names = ('entry', 'device_begin', 'upload_finish', 'device_end', 'executor_end',
                 'sequence_begin', 'sequence_end', 'issue')
        self.rows = [[i, name, 5*i+2, 5*i+3, 0, 0, 0, 4096, 0, 0, 512, i, 0,
                      0, 0, 0, 0, 100*i, 100*i] for i, name in enumerate(names)]
        self.census = [1, 2, 34002, 2870658955272270130, 0, 1, 34, 35, 40, 41] + [0]*7+[34002]

    def test_loss_then_recovery(self):
        self.rows[4][4:7] = [3, 3, 0]
        self.rows[5][6] = 3
        self.assertEqual(stages(self.rows, self.census, 39), self.rows)

    def test_lost_at_issue(self):
        self.rows[-1][4:7] = [1, 1, 0]
        with self.assertRaises(ValueError):
            stages(self.rows, self.census, 39)
        self.census[15] += 1
        self.census[-1] -= 1
        self.assertEqual(stages(self.rows, self.census, 39), self.rows)

    def test_reject_clock_pressure_and_advice_inconsistency(self):
        for i, j, x in [(1, 1, 'issue'), (2, 2, 7), (2, 6, 1), (2, 8, 1),
                        (4, 10, 0), (4, 11, 0), (3, 15, 2), (5, 17, 1)]:
            with self.subTest(sample=i, field=j), self.assertRaises(ValueError):
                bad = [row.copy() for row in self.rows]
                bad[i][j] = x
                stages(bad, self.census, 39)

    def test_changed_rows(self):
        with self.assertRaises(ValueError):
            indices(b'{"pp":[]}')
