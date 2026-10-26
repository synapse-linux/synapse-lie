# SPDX-License-Identifier: MIT
"""Qualify final-source acceptance without replaying model effects."""
import copy
import importlib.util
from pathlib import Path
import unittest

root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('qualification',root/'tools/agent-usefulness-qualification.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)

class PatchPolicy(unittest.TestCase):
    def setUp(self):
        self.item=next(i for i in driver.cases(driver.CASES) if i['id']=='sum-final-element')
        self.current=self.item['source'];self.patches=[]
    def patch(self,old,new):
        before=self.current;self.current=before.replace(old,new,1)
        self.patches.append({'intent':{'arguments':{'path':self.item['target'],'expected_sha256':driver.sha(before.encode()),'old_text':old,'new_text':new}},'result':{'sha256':driver.sha(self.current.encode()),'bytes':len(self.current.encode())}})
    def correction(self):
        self.patch('i + 1 < count','i < count')
        self.patch('    int result = 0;','    if (!count) return 0;\n    int result = 0;')
        self.patch('    if (!count) return 0;\n','')
    def test_single_and_final_accept_one_patch(self):
        self.patch('i + 1 < count','i < count')
        for mode in ('single','final'):self.assertEqual(driver.patch_sequence(self.patches,self.item,mode),1)
    def test_final_counts_corrections_and_keeps_single_refusal(self):
        self.correction();self.assertEqual(driver.patch_sequence(self.patches,self.item,'final'),3)
        with self.assertRaises(ValueError):driver.patch_sequence(self.patches,self.item,'single')
    def test_refuses_wrong_file_hash_result_or_length(self):
        self.correction()
        for section,key,value in [('arguments','path','other.c'),('arguments','expected_sha256','0'*64),('result','sha256','0'*64),('result','bytes',1)]:
            bad=copy.deepcopy(self.patches)
            (bad[1]['intent'][section] if section=='arguments' else bad[1][section])[key]=value
            with self.assertRaises(ValueError):driver.patch_sequence(bad,self.item,'final')
    def test_refuses_wrong_final_source_and_missing_patch(self):
        self.patch('i + 1 < count','i + 2 < count')
        with self.assertRaises(ValueError):driver.patch_sequence(self.patches,self.item,'final')
        with self.assertRaises(ValueError):driver.patch_sequence([],self.item,'final')

if __name__=='__main__':unittest.main()
