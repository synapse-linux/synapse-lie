# SPDX-License-Identifier: MIT
"""Regression cases for matched eight-user core cohorts and state identity."""
import hashlib
import struct
import unittest

from c8_factorial import FLAGS
from c8_serial_compare import (ARMS, ORDERS, commands, intervals, pauses, reviewer, state_delta,
                               summary, table, typed_sections)
from test_c8_serial import events


def cohorts():
    rows = []
    for i, order in enumerate(ORDERS, 1):
        for key in order:
            ar = key == "A"
            arm = ARMS[key]
            rows.append(dict(name=f"q2-{arm}-{i}-bench", arm=arm,
                             ns=dict(prefill=(50 if key == "B" else 51)*10**9,
                                     decode=(12 if ar else 13)*10**9, wall=70*10**9),
                             service_ns=(11 if ar else 12)*10**9, executor_calls=135 if ar else 99,
                             calls_by_user=[128]*8 if ar else [91, 87, 83, 87, 95, 88, 78, 85],
                             drafted=0 if ar else 686, accepted=0 if ar else 330))
    return rows


class Compare(unittest.TestCase):
    def test_release_before_resumption(self):
        lines = events()
        grants = intervals(lines)
        self.assertEqual([g["width"] for g in grants], list(range(1, 9)))
        self.assertTrue(all(g["release"] < g["next_decode"] for g in grants))
        with self.assertRaisesRegex(ValueError, "lost"):
            intervals([line for line in lines if " 13 0 1 " not in line])

    def test_interleaving_between_two_prefill_chunks(self):
        lines = events()
        second = next(i for i, line in enumerate(lines) if line.endswith(" 1 0 1 2 2048 2048 0"))
        for replacement, reason in [
                ("3 0 1 1 8192 1 0", "overlap"),
                ("1 0 1 3 2048 2048 0", "owner"),
                ("12 0 1 3 0 0 0", "overlap"),
                ("13 0 1 2 2048 0 0", "early"),
                ("1 0 1 2 4096 2048 0", "frontier")]:
            with self.subTest(event=replacement), self.assertRaisesRegex(ValueError, reason):
                bad = lines.copy()
                bad[second] = " ".join(lines[second].split()[:3])+" "+replacement
                intervals(bad)

    def test_one_chunk_per_cold_user(self):
        lines = []
        def emit(kind, users, pos, size):
            rows = " ".join(f"{u} {pos} {size} 0" for u in users)
            lines.append(f"G01_HTTP trace {len(lines)+1} {kind} 0 {len(users)} {rows}")
        for u in range(1, 9):
            emit(0, [u], 0, 0)
        for u in range(1, 9):
            emit(12, [u], 0, 0)
            emit(1, [u], 0, 2048)
            emit(2, [u], 2048, 2048)
            emit(13, [u], 2048, 0)
            emit(3, range(1, u+1), 2048, 1)
            emit(4, range(1, u+1), 2049, 1)
        self.assertEqual([g["width"] for g in intervals(lines, prompt_tokens=2048)], list(range(1, 9)))
        with self.assertRaisesRegex(ValueError, "early"):
            intervals(lines)
        with self.assertRaisesRegex(ValueError, "missing"):
            intervals(lines[:-1], prompt_tokens=2048)

    def test_gap_population_is_per_user(self):
        diagnostic = dict(decode_gaps=686, decode_gap_ns=200, gap_other_service_ns=198, blocked_ns=0)
        self.assertEqual(pauses(diagnostic, 694)["other_service_ns"], 198)
        with self.assertRaisesRegex(ValueError, "per-user"):
            pauses(diagnostic, 99)
        with self.assertRaisesRegex(ValueError, "per-user"):
            pauses(dict(diagnostic, gap_other_service_ns=201), 694)

    def test_orders_and_executables(self):
        argv = ["/old/probe", "--mtp", "--tokens-file", "/old/tokens.json", "--output", "/old/x"]
        base = dict(work=[{}, {}, {}, {}, dict(argv=argv, env={"FIXED": "1"})],
                    label="old", assets={k: dict(path="/old/"+k) for k in ("bench", "probe")})
        work = commands(base, "current")
        self.assertEqual(len(work), 23)
        self.assertIn("--mtp", argv)
        for index, step in enumerate(work[2:]):
            _, arm, number, kind = step["name"].split("-")
            self.assertEqual(kind, "probe" if index < 3 else "bench")
            self.assertEqual(int(number), index//3)
            self.assertEqual(step["argv"][0], "/old/"+kind)
            self.assertIn("/current/tokens.json", step["argv"])
            self.assertEqual("--mtp" in step["argv"], arm != "ar")
            self.assertEqual(step["env"]["FIXED"], "1")
            for flag in FLAGS:
                self.assertEqual(step["env"][flag], "1" if arm == "both" else "0")
        with self.assertRaisesRegex(ValueError, "auditor version"):
            reviewer("def review_serial(): pass")

    def test_compute_calls_against_completed_output(self):
        result = summary(cohorts())
        self.assertTrue(result["pp_lead"] and result["tg_within_spread"])
        self.assertTrue(result["effects"]["mtp"]["decode"]["disjoint_loss"])
        self.assertFalse(result["effects"]["selectors"]["decode"]["disjoint_loss"])
        self.assertEqual(result["phases"]["mtp"]["decode"]["pooled"], 1024/13)
        mtp = result["service"]["mtp"]
        self.assertEqual(mtp["rows"], 6*694)
        self.assertEqual(mtp["tokens_per_call"], 1024/99)
        self.assertEqual(mtp["break_even_ms"], 11000/99)
        self.assertAlmostEqual(mtp["required_cost_cut_pct"], 100/12)
        self.assertEqual(len(table(result).splitlines()), 5)

    def test_no_offsets_or_probes(self):
        rows = cohorts()
        for invalid in (rows[:-1], rows[::-1], [dict(rows[0], name="q2-ar-0-probe"), *rows[1:]]):
            with self.assertRaisesRegex(ValueError, "misordered"):
                summary(invalid)
        rows[1]["accepted"] += 1
        rows[2]["accepted"] -= 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            summary(rows)

    def test_separate_phase_decisions(self):
        rows = cohorts()
        rows[2]["ns"].update(prefill=51*10**9, decode=16*10**9)
        result = summary(rows)
        self.assertGreater(result["effects"]["selectors"]["prefill"]["pooled_pct"], 1.361)
        self.assertFalse(result["pp_lead"])  # one tie
        self.assertFalse(result["tg_within_spread"])
        for row in rows:
            if row["arm"] == "both":
                row["ns"]["prefill"] = 50900000000
        self.assertFalse(summary(rows)["pp_lead"])  # small lead in every order

    def test_per_user_sections(self):
        parts = ["G01_PART 0 3 2 1 1 4 4 sha", "G01_HC x"]
        self.assertEqual(typed_sections(parts*8, 1)[7][3, 2], ((1, 1, 4, 4), "sha"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            typed_sections(parts[:1]+parts*8, 1)
        with self.assertRaisesRegex(ValueError, "population"):
            typed_sections(parts*7, 1)

    def test_unchanged_target_and_lazy_cursor(self):
        def cursor(n):
            return (1, 1, 4, 4), hashlib.sha256(struct.pack("<I", n)).hexdigest()

        ar = {(12, 0): cursor(0), (3, 0): ("descriptor", "target")}
        mtp = dict(ar)
        mtp[12, 0] = cursor(8191)
        for role in (13, 65538, 65539):
            mtp[role, 0] = ("descriptor", "aux")
        for role, size in ((3, 8387584), (4, 8387584), (9, 4193792), (10, 524032)):
            mtp[role, 48] = ((size,), hashlib.sha256(bytes(size)).hexdigest())
        self.assertEqual(state_delta(ar, mtp), 1)
        short = dict(mtp)
        short[12, 0] = cursor(2047)
        for role, size in ((3, 2096128), (4, 2096128), (9, 1048064), (10, 130816)):
            short[role, 48] = ((size,), hashlib.sha256(bytes(size)).hexdigest())
        self.assertEqual(state_delta(ar, short, prompt_tokens=2048), 1)
        with self.assertRaisesRegex(ValueError, "cursor"):
            state_delta(ar, short)
        for key, value in [((12, 0), cursor(0)), ((3, 0), ("descriptor", "changed")),
                           ((9, 48), ((4193792,), "nonzero"))]:
            with self.assertRaises(ValueError):
                state_delta(ar, {**mtp, key: value})
