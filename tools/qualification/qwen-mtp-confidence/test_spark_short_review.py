# SPDX-License-Identifier: MIT
import json
import unittest

from spark_release import digest
from spark_short_cases import cases, EXPECTED, fixture, score, TOOL, wire
from spark_short_review import physical_ids, resumption, timeline


def cohort():
    trace = []
    def add(kind, jobs, pos=0, size=0):
        rows = [(j, pos, size, 0) for j in jobs]
        trace.append((len(trace)+1, len(trace)+1, kind, 0, rows))
    for job in range(1, 9):
        add(0, [job])
    for job in range(1, 9):
        add(12, [job])
        add(1, [job], 0, 2048)
        add(2, [job], 2048, 2048)
        add(1, [job], 2048, 739)
        add(2, [job], 2787, 739)
        add(13, [job], 2787)
    add(3, range(1, 9), 2787, 1)
    add(4, range(1, 9), 2788, 1)
    for job in range(1, 9):
        add(11, [job])
    return trace


class ShortTaskReview(unittest.TestCase):
    def test_archived_requests(self):
        # Original g01-spark-q4-grouped-tail-quality-20261212-r1 inputs.
        self.assertEqual({name: digest(wire(req)) for name, req in cases().items()}, {
            'late-correction': '84969e628d71b9049010f12227f80059f5dbc6c0a1e83782df79e2911c20e2b8',
            'ordered-total': '0c92181777a313d8dfe8f1eca822ee6b3f2accb98c61fca6b478d9291fe97120',
            'tool-result': '4d24f2b73894fa6d6cbd914ef83d367212fb19ff6f30fada2536f5a07f765cb3'})
        self.assertEqual(len(set(map(wire, fixture().values()))), 8)
        for key, req in fixture().items():
            task, count = key.rsplit('-', 1)
            text = req['messages'][0]['content']
            self.assertEqual(text.count('Unrelated survey '), 3*int(count))
            keep = lambda s: [v for v in s.splitlines() if not v.startswith('Unrelated survey ')]
            original = cases()[task]
            self.assertEqual(keep(text), keep(original["messages"][0]["content"]))
            self.assertEqual(dict(req, messages=[]), dict(original, messages=[]))

    def test_strict_grading(self):
        for name in ('late-correction', 'ordered-total'):
            raw = json.dumps(EXPECTED[name])
            def valid(text):
                return score(name, dict(choices=[dict(message=dict(content=text), finish_reason='stop')]))
            self.assertTrue(valid(raw))
            self.assertFalse(valid(raw.replace('23}', '23.0}').replace('189}', '189.0}')))
            self.assertFalse(valid('{"total":1,'+raw[1:]))
        fields = json.dumps(EXPECTED['tool-result'])
        fn = dict(name=TOOL, arguments=fields)
        item = dict(type="function", function=fn)
        answer = dict(choices=[dict(finish_reason="tool_calls", message=dict(tool_calls=[item]))])
        self.assertTrue(score("tool-result", answer))
        for bad in (fields.replace("7}", "true}"), '{"quantity":0,'+fields[1:], '{}'):
            fn["arguments"] = bad
            self.assertFalse(score("tool-result", answer))
        fn.update(name="wrong", arguments=fields)
        self.assertFalse(score("tool-result", answer))

    def test_serial_turns(self):
        events = cohort()
        jobs, batches, advances = timeline(events, 8)
        self.assertEqual((len(jobs), batches, sum(advances.values())), (16, {8: 1}, 8))
        for wrong in (events[1:], events[:-1], events[:11]+events[56:58]+events[11:],
                      events[:11]+events[14:17]+events[11:14]+events[17:],
                      events[:12]+events[13:], events[:11]+events[12:],
                      events[:10]+[(0, 0, 14, 0, [(1, 1, 1, 0)])]+events[10:]):
            with self.assertRaises(ValueError):
                timeline(wrong, 8)
        with self.assertRaises(ValueError):
            timeline(events, 1)

    def test_eligible_peers_get_a_batch_between_turns(self):
        trace = []
        for i in range(1, 9):
            rows = [(j, 0, 1, 0) for j in range(1, i+1)]
            for kind in (12, 13, 3):
                trace.append((len(trace), 1, kind, 0, rows if kind == 3 else rows[-1:]))
        self.assertEqual(resumption(trace), list(range(1, 9)))
        for broken in (trace[:2]+trace[3:], trace[:-1],
                       trace[:5]+[(5, 1, 3, 0, [(1, 0, 1, 0)])]+trace[6:]):
            with self.assertRaises(ValueError):
                resumption(broken)

    def test_actual_prefix_and_ids(self):
        lines = []
        jobs = []
        for j in range(1, 9):
            jobs.extend([(j, 0, 1), (j, 1, 1)])
            lines.extend(["G01_HTTP begin 1", f"G01_INPUT 1 {j}", "G01_HTTP end 0",
                          "G01_HTTP begin 2", f"G01_INPUT 2 {j} 7", "G01_HTTP end 0",
                          f"G01_HTTP id {j} 15"])
        keys, streams = physical_ids(lines, jobs)
        self.assertEqual(len(streams), 8)
        self.assertEqual(streams[keys[4]]['output_tokens'], 1)
        for idx, bad in ((4, "G01_INPUT 2 77 7"), (0, "G01_HTTP begin 2"),
                         (2, "G01_HTTP end 1"), (6, "G01_HTTP id 1 -1")):
            with self.assertRaises(ValueError):
                physical_ids(lines[:idx]+[bad]+lines[idx+1:], jobs)
