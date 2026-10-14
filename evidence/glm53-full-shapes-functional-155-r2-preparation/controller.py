#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Evidence-only serial controller for the frozen functional envelope."""
import datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
envelope_path=Path(sys.argv[1]).resolve()
e=json.loads(envelope_path.read_text());envelope_hash=sha(envelope_path)
assert e["host"]=="192.168.5.155" and e["models"]=={}
assert sha(__file__)==e["controller_sha256"]
prep=ROOT/e["preparation_directory"]
authorization=json.loads((ROOT/e["owner_authorization_path"]).read_text())
assert authorization["host"]==e["host"] and authorization["exclusive_host_reserved_to"]=="GLM feature/glm53-flash-antirez"
assert authorization["peer_confirmation_required"] is False
assert sha(ROOT/e["owner_authorization_path"])==e["owner_authorization_sha256"]
records=[];start=time.monotonic()
summary=prep/"execution.json"
assert not summary.exists()
def probe(previous):
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==e["boot"]
    r=subprocess.run([shutil.which("findmnt"),"-n","-o","UUID","--target",e["epoch"]],capture_output=True,text=True)
    assert r.returncode==0 and r.stdout.strip()==e["filesystem_UUID"]
    assert not os.listdir("/sys/class/kfd/kfd/proc")
    available=next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    assert available>=e["minimum_available_memory_bytes"]
    lock=Path(e["epoch"],"gpu.lock");s=lock.stat()
    assert {"device":s.st_dev,"inode":s.st_ino}==e["lease"]
    registry=Path(e["epoch"],"runs.jsonl")
    last=json.loads(registry.read_text().splitlines()[-1])
    assert last["event"]=="release" and last["run_id"]==previous
    if previous==e["previous_run_id"]:assert sha(registry)==e["initial_registry_sha256"]
    for p,h in e["source_sha256"].items():assert sha(ROOT/p)==h,p
    return sha(registry)
previous=e["previous_run_id"];exit_code=0
try:
    for index,stage in enumerate(e["stages"]):
        assert time.monotonic()-start<e["enclosing_elapsed_ceiling_seconds"]
        assert sha(ROOT/stage["argv"][0])==stage["executable_sha256"]
        registry_hash=probe(previous)
        run_id=e["run_id_prefix"]+"-"+stage["id"]
        plan={"schema":"synapse-lie.glm53-gpu155-window.v1","host":e["host"],
          "boot":e["boot"],"filesystem_UUID":e["filesystem_UUID"],"epoch":e["epoch"],
          "lease":e["lease"],"previous_registry_sha256":registry_hash,"run_id":run_id,
          "command":stage["argv"],"executable_sha256":stage["executable_sha256"],
          "timeout_seconds":stage["child_timeout_seconds"],"cpu_limit_celsius":e["cpu_limit_celsius"],
          "source":e["source_sha256"]|{str(envelope_path.relative_to(ROOT)):envelope_hash},
          "models":{},"original_weight_access":False,"host_checks":[],
          "environment":{"LC_ALL":"C","TZ":"UTC"},"bench":False,
          "coordination_envelope_sha256":envelope_hash,"stage_index":index,
          "scope":stage["scope"],"checkpoint":e["implementation_checkpoint"]}
        pp=prep/(stage["id"]+"-plan.json")
        with pp.open("x") as f:json.dump(plan,f,indent=2);f.write("\n")
        argv=["python3","tools/run-glm53-gpu-155.py","--plan",str(pp)]
        begin=now();p=subprocess.run(argv,cwd=ROOT,capture_output=True,text=True)
        rec={"id":stage["id"],"run_id":run_id,"plan_path":str(pp.relative_to(ROOT)),
           "plan_sha256":sha(pp),"argv":argv,"started":begin,"runner_exit_code":p.returncode,
           "runner_stdout":p.stdout,"runner_stderr":p.stderr}
        records.append(rec)
        rd=ROOT/"evidence"/run_id
        if (rd/"release.json").exists():
            closure_argv=["python3","tools/verify-glm53-gpu-closure.py","--plan",str(pp)]
            c=subprocess.run(closure_argv,cwd=ROOT,capture_output=True,text=True)
            rec.update({"closure_argv":closure_argv,"closure_exit_code":c.returncode,
                "closure_stdout":c.stdout,"closure_stderr":c.stderr})
        else:rec["closure_exit_code"]=None
        rec["finished"]=now()
        print(json.dumps(rec),flush=True)
        if p.returncode or rec["closure_exit_code"]!=0:
            exit_code=1;break
        previous=run_id
except BaseException as exc:
    exit_code=1
    records.append({"controller_error":repr(exc),"at":now()})
finally:
    data={"envelope_sha256":envelope_hash,"records":records,"controller_exit_code":exit_code,
      "elapsed_seconds":time.monotonic()-start,"finished":now(),
      "all_requested_stages_completed":len(records)==len(e["stages"]) and exit_code==0,
      "no_replay":True,"performance_claim":False}
    with summary.open("x") as f:json.dump(data,f,indent=2);f.write("\n")
    print(json.dumps({"summary":str(summary),"controller_exit_code":exit_code}),flush=True)
sys.exit(exit_code)
