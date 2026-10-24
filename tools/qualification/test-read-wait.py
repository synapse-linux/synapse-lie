# SPDX-License-Identifier: MIT
"""CPU-only integrity/refusal checks; no probe or model is executed."""
import copy
import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("read_wait", Path(__file__).with_name("read-wait-decode.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)


class ReadWait(unittest.TestCase):
    def setUp(self):
        self.config = dict(begin=100,end=200,tgid=41,cookie=11)
        common = dict(version=1,size=96,tid=42,tgid=41,cookie=11,read_start_ns=10,offset=100,bytes=40)
        self.events = [dict(common,kind=2,start_ns=12,end_ns=24,value0=20,value1=2,result=0,stack_id=0),
                       dict(common,kind=1,start_ns=10,end_ns=30,value0=8,value1=12,result=40,stack_id=-1)]
        self.lifecycle = [dict(ready=True,uid=1000,gid=1000,start_ns=1,attach_mode="LINK"),
            dict(stack_id=0,addresses=[4096,4128]),
            dict(exit_code=0,reason="requested",links_closed=True,frames_drained=True,end_ns=40,
                 samples=2,bytes=200,selected=1,completed=1,read_events=1,off_cpu_events=1,wait_events=1,
                 **{k:0 for k in rw.ERRORS})]

    def data(self):
        return b"LIERDW01"+b"".join(rw.WIRE.pack(*(e[k] for k in rw.FIELDS)) for e in self.events)

    def decode(self):
        return rw.decode(self.data(),self.config,self.lifecycle,[(4096,"wait_for_folio"),(4128,"file_read")])

    def test_accounting(self):
        result=self.decode()
        self.assertEqual((result["read_cpu_sum_ns"],result["off_cpu_sum_ns"]),(8,12))
        self.assertEqual(result["stacks"][0]["before_observed_wakeup_ns"],8)
        self.assertEqual(result["stacks"][0]["after_observed_wakeup_ns"],4)
        self.assertEqual(result["stacks"][0]["frames"][1]["symbol"],"file_read")

    def test_missing_wake_is_unknown(self):
        self.events[0]["value0"]=0
        s=self.decode()["stacks"][0]
        self.assertEqual((s["unknown_wakeup_ns"],s["before_observed_wakeup_ns"],s["after_observed_wakeup_ns"]),(12,0,0))

    def test_event_corruption(self):
        for i,key,value in [(0,"cookie",12),(0,"tgid",1),(0,"stack_id",1),(0,"value0",25),
                (0,"start_ns",9),(0,"end_ns",31),(0,"offset",101),(1,"value0",9),
                (1,"start_ns",11),(1,"result",41),(1,"bytes",101),(1,"kind",3),(1,"size",95),
                (1,"version",2),(1,"stack_id",0),(1,"end_ns",41),(1,"read_start_ns",9)]:
            with self.subTest(key=key,index=i):
                old=self.events[i][key];self.events[i][key]=value
                with self.assertRaises(ValueError):self.decode()
                self.events[i][key]=old

    def test_incomplete_lifecycle(self):
        for k,value in [(k,1) for k in rw.ERRORS]+[("selected",2),("samples",3),("wait_events",2),
                ("frames_drained",False),("links_closed",False),("exit_code",1),("reason","cancelled"),("bytes",199)]:
            with self.subTest(key=k):
                old=self.lifecycle[-1][k];self.lifecycle[-1][k]=value
                with self.assertRaises(ValueError):self.decode()
                self.lifecycle[-1][k]=old

    def test_missing_interval(self):
        self.events.pop(0)
        self.lifecycle[-1].update(samples=1,bytes=104,off_cpu_events=0,wait_events=0)
        with self.assertRaisesRegex(ValueError,"missing off-CPU"):self.decode()

    def test_overlapping_waits(self):
        self.events.insert(0,copy.deepcopy(self.events[0]))
        self.lifecycle[-1].update(samples=3,bytes=296,off_cpu_events=2,wait_events=2)
        with self.assertRaisesRegex(ValueError,"overlaps"):self.decode()

    def test_parallel_sums_are_not_union(self):
        other=copy.deepcopy(self.events)
        for e in other:e["tid"]=43
        self.events+=other
        self.lifecycle[-1].update(samples=4,bytes=392,selected=2,completed=2,read_events=2,off_cpu_events=2,wait_events=2)
        r=self.decode()
        self.assertEqual((r["read_wall_sum_ns"],r["read_interval_union_ns"]),(40,20))
        self.assertEqual((r["off_cpu_sum_ns"],r["off_cpu_interval_union_ns"]),(24,12))

    def test_truncated_empty_and_symbols(self):
        for data in (self.data()[:-1],b"",b"LIERDW01"):
            with self.assertRaises(ValueError):rw.decode(data,self.config,self.lifecycle)
        with self.assertRaises(ValueError):rw.symbols("0000000000000000 T hidden")


def cli(helper):
    good=["--object","/nonexistent-read-wait-object","--seconds","1","--max-events","10",
          "--inode","7","--device","34","--begin","0","--end","4096","--cookie","283",
          "--uid","1000","--gid","1000","--root-id","257","--tgid","1234"]
    cases=[[],["--tgid"],good+["--tgid","1"],good+["--unknown","1"]]
    for key,bad in (("--seconds","0"),("--seconds","1801"),("--max-events","8000001"),
            ("--inode","-1"),("--device","4294967296"),("--uid","0"),("--gid","0"),
            ("--end","0"),("--root-id","0"),("--tgid","0"),("--tgid","2147483648")):
        cmd=good.copy();cmd[cmd.index(key)+1]=bad;cases.append(cmd)
    for cmd in cases:
        r=subprocess.run([helper]+cmd,capture_output=True,text=True,timeout=10)
        assert r.returncode==2 and not r.stdout and "Usage:" in r.stderr and '"ready":true' not in r.stderr,r
    print(json.dumps(dict(actual_cli_refusals=len(cases),probe_attached=False,GPU_used=False)))


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--helper":cli(sys.argv[2])
    else:unittest.main()
