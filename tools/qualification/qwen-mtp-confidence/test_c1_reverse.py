# SPDX-License-Identifier: MIT
import json
import unittest

from c1_reverse import LIMIT, aligned, check_command, owner, prefill, preparation


def sample():
    # A two-token MTP return occupies one row. The final row has a smaller reservation.
    events = []
    calls = []

    def event(kind, clock, duration, pos, size):
        events.append([len(events)+1, kind, clock, duration, 0, [[7, pos, size, 0]]])

    event(0, 0, 0, 0, 0)
    event(1, 1, 0, 0, 2048)
    event(2, 100, 98, 2048, 2048)
    when, pos = 110, 2048
    for i, size in enumerate([2]*60+[1]*8):
        event(3, when, 0, pos, min(2, 2176-pos))
        calls.append([i, 1, when+4, when+92, 23, [1, 5, 5], [2, 40, 30]]+[[0, 0, 0]]*4)
        pos += size
        event(4, when+105, 100, pos, size)
        when += 110
    event(11, when, 0, pos, 0)
    return events, calls


def observe(events, rows):
    lines = ["G01_INTERVALS "+json.dumps([0, len(events), 0, 68])]
    lines += ["G01_EVENT "+json.dumps(r) for r in events]
    lines += ["G01_TG "+json.dumps(r) for r in rows]
    return owner(lines, dict(decode_calls=68, decode_ns=6800, output_tokens=128, checkpoint_decode_ns=6810))


class ReverseTest(unittest.TestCase):
    def test_equal_output_is_insufficient_for_equal_prefill_work(self):
        info = dict(available=True, timing_valid=True, observed_wait_ns=1024, submitted=1,
                    bound=1, consumed=1, tickets=0, io_outstanding=0, io_failures=0,
                    discarded=0, cache_hits=0, prepared_bytes=20971520, consumed_bytes=20971520,
                    read_bytes=10257600, read_calls=32055)
        grid = dict(matrix_dense=0, matrix_sparse=0, scalar_dense=12, scalar_sparse=0,
                    geometry_refusals=0, mask_pitch_refusals=0, attention_rows=24576)
        dispatch = dict(supported=True, exact=True, pending=False, overflowed=False,
                        confirmed_batches=1, unconfirmed_batches=0, confirmed=grid)
        row = dict(preparation=info, prefill_attention_dispatch=dispatch)
        self.assertEqual(preparation(row)["read_calls"], 32055)
        with self.assertRaisesRegex(ValueError, "PLE workload"):
            preparation(dict(row, preparation=dict(info, read_calls=32054)))
        grid.update(scalar_dense=11, matrix_dense=1)
        with self.assertRaisesRegex(ValueError, "attention dispatch"):
            preparation(row)

    def test_prefill_stages_have_their_own_clock(self):
        events, _ = sample()
        lines = ["G01_EVENT "+json.dumps(r) for r in events[:3]]
        lines += ["G01_IO [0,1,1,1,0,3201,11,0]",
                  "G01_PLE [0,1,32768,5242880,1,28,2,10,12,30,43,98]"]
        row = prefill(lines)
        self.assertEqual(row["process_io"], dict(rchar=3200, syscr=10, read_bytes=0))
        self.assertEqual((row["pending_ns"], row["wait_ns"]), (16, 18))
        with self.assertRaisesRegex(ValueError, "exceeds prefill"):
            prefill(lines[:-1]+[lines[-1].replace("98]", "105]")])
        with self.assertRaisesRegex(ValueError, "missing I/O samples"):
            prefill(lines+[lines[-2]])

    def test_partition_and_reservations(self):
        rows = observe(*sample())
        self.assertEqual(len(rows), 68)
        self.assertEqual((rows[0]["stream_ns"], rows[0]["other_ns"], rows[0]["outside_ns"]),
                         (40, 43, 12))
        self.assertEqual(rows[-1]["position"], 2175)
        self.assertEqual(rows[-1]["reserved"], 1)

    def test_corrupted_observations(self):
        for part, idx, field, value in ((1, 3, 0, 2), (1, 0, 1, 2), (1, 0, 5, [1, 80, 80]),
                                        (1, 0, 6, [1, 40, 20]), (1, 1, 4, -1), (1, 0, 4, 1.0),
                                        (0, 4, 3, 99), (0, 3, 5, [[7, 2048, 1, 0]]),
                                        (0, 4, 5, [[7, 2049, 2, 0]])):
            fixture = sample()
            fixture[part][idx][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                observe(*fixture)
        events, records = sample()
        with self.assertRaises(ValueError):
            observe(events, records[:-1])

    def test_diagnostic_excess_and_call_alignment(self):
        series = {k: observe(*sample()) for k in "abcd"}
        late = series["b"][2]
        for field in ("service_ns", "other_ns"):
            late[field] += LIMIT+1
        result = aligned(series)
        self.assertEqual(result["b"]["outliers"][0]["index"], 2)
        self.assertFalse(result["d"]["outliers"])
        self.assertEqual(result["d"]["totals_ns"]["service"], 6800)
        series["b"][2]["reserved"] = 3
        with self.assertRaisesRegex(ValueError, "unmatched"):
            aligned(series)

    def test_scope_keeps_probes_separate(self):
        ref = dict(name="run", argv=["/a/bench", "--tokens-file", "/a/tokens.json",
                                     "--output", "/a/run.jsonl"], env={})
        check_command(ref, ref, "right", False)
        for item in (dict(ref, env={"G01_COHORT_POLICY": "inherited"}),
                     dict(ref, argv=ref["argv"]+["--diagnostics"]),
                     dict(ref, argv=["observed"]+ref["argv"][1:])):
            with self.assertRaises(ValueError):
                check_command(item, ref, "right", False)
        with self.assertRaises(ValueError):
            check_command(ref, ref, "quad", False)
