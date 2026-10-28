#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject wrong actual local geometry before shared numerical review."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

m=module('local_chain_reader','review-hc-local-chain.py')
retained=module('retained_chain_tests','test-hc-register-chain-review.py')
SYMBOLS=retained.SYMBOLS

def graph(comparison,g,i):
    row=retained.graph(g,i)
    if row['stage']==2:
        actual=2 if row['arm'] else m.COMPARISONS[comparison]
        row['grid']=[16,40,1]if actual==0 else[32,80,1]
        row['block']=[256 if actual==2 else 512,1,1]
    return row

def records(comparison):
    return [graph(comparison,g,i)for g in [0,1,2]for i in range(6 if g==0 else 9)]

class Reader(unittest.TestCase):
    def test_every_actual_graph_and_control_geometry(self):
        for comparison in m.COMPARISONS:
            rows=records(comparison);m.graphs(rows,SYMBOLS,comparison)
            self.assertEqual(sum(len(r['arguments'])for r in rows),296)
            for i,row in enumerate(rows):
                for key in ['grid','block']:
                    for dim in range(3):
                        for value in [row[key][dim]+1,False]:
                            bad=copy.deepcopy(rows);bad[i][key][dim]=value
                            with self.assertRaises(ValueError):m.graphs(bad,SYMBOLS,comparison)
                for j in range(len(row['arguments'])):
                    bad=copy.deepcopy(rows);bad[i]['arguments'][j]^=1
                    with self.assertRaises(ValueError):m.graphs(bad,SYMBOLS,comparison)

    def test_wrong_control_not_silently_normalized(self):
        for comparison in m.COMPARISONS:
            rows=records(comparison)
            for i,row in enumerate(rows):
                if row['stage']!=2:continue
                for grid,block in [([16,40,1],[512,1,1]),([32,80,1],[512,1,1]),([32,80,1],[256,1,1])]:
                    if (grid,block)==(row['grid'],row['block']):continue
                    bad=copy.deepcopy(rows);bad[i]['grid']=grid;bad[i]['block']=block
                    with self.assertRaises(ValueError):m.graphs(bad,SYMBOLS,comparison)
            with self.assertRaises(ValueError):m.graphs(rows,SYMBOLS,'unregistered')

    def test_parent_alias_ownership_and_inventory_checks_retained(self):
        for comparison in m.COMPARISONS:
            rows=records(comparison)
            for wrong in [rows[:-1],rows+rows[-1:],rows[::-1]]:
                with self.assertRaises(ValueError):m.graphs(wrong,SYMBOLS,comparison)
            bad=copy.deepcopy(rows);bad[1]['spans'][10]=bad[1]['spans'][0].copy()
            with self.assertRaises(ValueError):m.graphs(bad,SYMBOLS,comparison)
            bad=copy.deepcopy(rows);bad[6]['spans']=bad[3]['spans']
            with self.assertRaises(ValueError):m.graphs(bad,SYMBOLS,comparison)

    def test_missing_actual_evidence_exits_one(self):
        with tempfile.TemporaryDirectory()as directory:
            p=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('review-hc-local-chain.py')),
              directory,'0'*64],capture_output=True,text=True)
            self.assertEqual(p.returncode,1)
            self.assertIs(json.loads(Path(directory,'independent-review.json').read_text())['passed'],False)

if __name__=='__main__':unittest.main()
