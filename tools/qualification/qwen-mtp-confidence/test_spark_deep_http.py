# SPDX-License-Identifier: MIT
import json
import unittest

from spark_deep_http import CASES, COMPLETED, PEERS, fixture, options


class DeepServerControls(unittest.TestCase):
    def test_questions(self):
        requests = fixture()
        self.assertEqual(len(PEERS), 7)
        self.assertEqual(set(requests), {*COMPLETED, 'victim', 'ninth'})
        self.assertEqual(len(set(map(json.dumps, requests.values()))), 11)
        text = requests['archive']['messages'][0]['content']
        self.assertLess(text.index('VIOLET'), 200)
        self.assertGreater(text.index('CEDAR'), len(text)-240)
        self.assertEqual(text.count('VIOLET') + text.count('CEDAR'), 2)
        self.assertGreater(len(text), 500000)
        for data in requests.values():
            self.assertTrue(data['stream'] and data['stream_options']['include_usage'])
            self.assertEqual(data['temperature'], 0)

    def test_no_scheduler_override(self):
        for _, width in CASES.values():
            args = options('server', 'model', 50000, 50001, width)
            for name, value in (('--context', 262144), ('--max-active', width),
                                ('--prefill-chunk', 2048), ('--kv-cache-ram-mb', 0),
                                ('--kv-live-session-cache', 'off'), ('--temperature', 0)):
                self.assertEqual(args.count(name), 1)
                self.assertEqual(args[args.index(name)+1], str(value))
            self.assertFalse(any('schedul' in arg or arg == '--mtp' for arg in args))
        with self.assertRaises(ValueError):
            options('server', 'model', 50000, 50000, 8)


if __name__ == '__main__':
    unittest.main()
