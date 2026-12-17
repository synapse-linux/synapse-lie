# SPDX-License-Identifier: MIT
"""Exercise restart boundaries and illegal overlaps without opening a socket."""
from pathlib import Path
import tempfile
import unittest

import c8_http_ssd as ssd
from test_c8_http_turns import scenario


def standalone(source):
    namespace = {"__name__": "offline"}
    exec(compile(source, "<frozen>", "exec"), namespace)
    return namespace


def split(fault=None):
    """Produce two synthetic scheduler logs. A disk hit has no RAM upload event."""
    original, marks, counts = scenario(fault)
    parts = [[], []]
    for seq, clock, kind, status, rows in ssd.audit.events(original):
        if kind in (9, 10):
            continue
        resumed = rows[0][0] != 1
        part = parts[int(resumed)]
        n = len(part)//2 + 1
        for key in ("second", "seven", "eight", "retired"):
            if marks[key] == seq:
                marks[key] = n
        data = " ".join(f"{job-resumed} {pos} {size} {code}" for job,pos,size,code in rows)
        part += [f"G01_HTTP tick {n} {clock}", f"G01_HTTP trace {n} {kind} {status} {len(rows)} {data}"]
    return parts, marks, counts


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = standalone(ssd.driver())
        cls.audit = standalone(ssd.reviewer())

    def trial(self, fault=None):
        logs, marks, counts = split(fault)
        lines, result = self.audit["joined"](*logs, marks)
        return self.audit["schedule"](lines, result, counts)

    def test_ssd(self):
        record = self.trial()
        self.assertEqual(len(record["grants"]), 10)
        self.assertEqual((record["peak"], record["wide"]), (8, 1))
        self.assertEqual([len(t["chunks"]) for t in record["turns"] if t["cached"]], [0, 3])
        self.assertEqual(len(record["suffix_batches"]), 1)

    def test_mutations(self):
        for fault in ("decode", "cold", "late", "false hit", "suffix", "credit", "short"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.trial(fault)

    def test_restart(self):
        (first, second), marks, _ = split()
        for a,b in ((first[:-2], second), (first, second[2:]), (first, first),
                    (second, first), (first, second+["G01_HTTP id 0 42"])):
            with self.assertRaises(ValueError):
                self.audit["joined"](a,b,marks)

    def test_shift_and_config(self):
        (_, second), marks, _ = split()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"log"
            log.write_text("\n".join(second)+"\n")
            self.assertEqual(self.client["observed"](log, 1, 9, 2), marks["second"])
        for mode in ("ar", "mtp"):
            args = ssd.ram.arguments("server","weights",40000,40001,mode)
            new = self.client["disk_args"](args, Path("/test/case"))
            self.assertEqual(new[-6:], ["--kv-disk-dir","/test/case-ssd","--kv-disk-space-mb",
                                       "440","--kv-disk-staging-mb","1024"])
            self.assertEqual([v for v,w in zip(new,args) if v != w], ["0"])
            self.assertEqual(self.client["fixture"](), ssd.ram.fixture())
            with self.assertRaises(ValueError):
                ssd.disk_args(new, Path("/test/case"))


if __name__ == "__main__":
    unittest.main()
