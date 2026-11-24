# SPDX-License-Identifier: MIT
import copy
import tempfile
import unittest
from pathlib import Path
import topk_repeat_review as r

class Review(unittest.TestCase):
    def test_tie_contract(self):
        s=[9.,8.,7.,7.,7.,1.]
        self.assertEqual(r.check_row(s,[0,1,2],3),r.check_row(s,[1,0,4],3))
        for bad in ([0,0,2],[0,1,9],[0,1,-1],[0,1,5],[0,2,3],[0,1]):
            with self.assertRaises(ValueError):r.check_row(s,bad,3)
    def test_membership_not_order(self):
        def report(pattern,h):
            return dict(passed=True,cases=[dict(case=i,shape=list(s),input_sha256='same',bounds=[],membership_hashes=[h if s[3]==pattern else ['fixed']]) for i,s in enumerate(r.SHAPES)])
        a=report(3,['x','x']);b=report(3,['y','x'])
        self.assertTrue(r.compare(a,b)['passed']);self.assertFalse(r.compare(a,b)['membership_repeatable'])
        self.assertTrue(r.compare(a,a)['membership_repeatable'])
        b=report(0,['different'])
        with self.assertRaises(ValueError):r.compare(a,b)
        b=copy.deepcopy(a);b['cases'][0]['input_sha256']='wrong'
        with self.assertRaises(ValueError):r.compare(a,b)
    def test_missing_files(self):
        with tempfile.TemporaryDirectory()as d:
            with self.assertRaises(FileNotFoundError):r.review(Path(d))
    def test_tail(self):
        s=r.SHAPES[3]
        for tail in range(4):
            v=r.values(s,tail);chosen=sorted(range(len(v)),key=lambda i:v[i],reverse=True)[:s[2]]
            bound=r.check_row(v,chosen,s[2]);self.assertEqual(bound['equal'],4)
            self.assertEqual(bound['selected_equal'],(3-tail)%4 or 4)

if __name__=='__main__':unittest.main()
