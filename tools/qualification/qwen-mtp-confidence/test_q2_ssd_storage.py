# SPDX-License-Identifier: MIT
"""Offline tests for the two private C8 stores. No host or GPU access."""
import unittest

from q2_ssd_row_report import check_store, check_space


def inventory():
    return {'.lie-prefix.lock': 0, **{f'{i:040x}.kv': 128 for i in range(8)}}


class StorageTest(unittest.TestCase):
    def test_strict_quota_and_names(self):
        self.assertEqual(check_store(inventory(), 1024), 1024)
        with self.assertRaises(ValueError):
            check_store(inventory(), 1023)
        for replacement in ('../other.kv', 'bench', 'a'*40+'.bin', 'F'*40+'.kv'):
            files = inventory()
            files[replacement] = files.pop('0'*40+'.kv')
            with self.assertRaises(ValueError):
                check_store(files, 1024)
        for name, value in [('.lie-prefix.lock', 1), ('0'*40+'.kv', -1),
                            ('0'*40+'.kv', 0), ('0'*40+'.kv', True)]:
            with self.assertRaises(ValueError):
                check_store({**inventory(), name: value}, 2048)

    def test_settled_volume_and_floor(self):
        start = 'File system\n/dev/test 4000 1000 3000 25% /home\n'
        end = '/dev/test 4000 1200 2800 30% /home\n'
        self.assertEqual(check_space(start, end, 2800), -200)
        for bad in (end.replace('test', 'other'), end.replace('4000', '4100'),
                    end.replace('/home', '/tmp'), '', end+end):
            with self.assertRaises(ValueError):
                check_space(start, bad, 0)
        with self.assertRaises(ValueError):
            check_space(start, end, 2801)
