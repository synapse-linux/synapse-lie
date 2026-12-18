# SPDX-License-Identifier: MIT
import unittest

import serving_chunks as chunks


def snapshots():
    values = []
    position = 0
    for i, size in enumerate((0, *chunks.SIZES, *chunks.SIZES)):
        position += size
        def counter(ns, scope):
            return dict(calls=6+i, tokens=position+282, duration_ns=1000+ns*i,
                        scope=scope, valid=True, failed_calls=0)
        pp = counter(11, "prepared_phase_union")
        pp.update(chunk_ns=i*11, chunk_calls=i, chunk_tokens=position)
        values.append(dict(time=i, job=7+(i>4), context=((i-1)%4)*512, tokens=size, cached=0,
                           pp=pp, executor=counter(10, "completed_executor_calls"),
                           tg=dict(calls=4+(i>=5), duration_ns=123+100*(i>=5), tokens=48+14*(i>=5))))
    return values


class Chunks(unittest.TestCase):
    def test_completed_clocks_ignore_observation_time(self):
        samples = snapshots()
        for x in samples:
            x["time"] *= 10000000
        out = chunks.partition(samples, [44, 44])
        self.assertEqual(out["chunks"], [dict(pp=11, executor=10, other=1)]*8)
        self.assertEqual((out["resume_tokens"], out["resume_ns"]), (14, 100))

    def test_lost_or_misattributed_call(self):
        inputs = snapshots()
        for key in ("context", "job", "cached", "tokens", "time"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                chunks.partition(inputs[:2]+[dict(inputs[2], **{key: 99})]+inputs[3:], [44,44])
        with self.assertRaisesRegex(ValueError, "missing snapshot"):
            chunks.partition(inputs[1:], [44,44])
        with self.assertRaisesRegex(ValueError, "prompt sum"):
            chunks.partition(inputs, [43,45])
        inputs[6]["tg"]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "inside cold"):
            chunks.partition(inputs, [44,44])

    def test_missing_resume(self):
        inputs = snapshots()
        for row in inputs[5:]:
            row["tg"]["calls"] -= 1
        with self.assertRaisesRegex(ValueError, "resume"):
            chunks.partition(inputs, [44,44])

    def test_rate_window_rolls_on_the_next_completion(self):
        samples = snapshots()
        samples[0]["pp"].update(chunk_ns=10**9, chunk_calls=6, chunk_tokens=282)
        chunks.partition(samples, [44,44])
        samples[0]["pp"]["chunk_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "rollover"):
            chunks.partition(samples, [44,44])

    def test_last_window_is_not_always_one_call(self):
        pp = dict(valid=True, scope="prepared_phase_union", chunk_calls=2, chunk_tokens=892, chunk_ns=22)
        trial = dict(warmup=True, repetition=0, final=dict(throughput=dict(prefill=pp)))
        self.assertEqual(chunks.last_window(trial,44), (2,22))
        trial.update(warmup=False, repetition=1)
        self.assertEqual(chunks.last_window(trial,44), (2,22))
        pp["chunk_tokens"] = 380
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            chunks.last_window(trial,44)
        pp.update(chunk_calls=1, chunk_tokens=380, chunk_ns=11)
        self.assertEqual(chunks.last_window(trial,44), (1,11))
