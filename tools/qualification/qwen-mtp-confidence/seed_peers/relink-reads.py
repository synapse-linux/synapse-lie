#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the Q4 qualification binaries, reusing the pinned device image."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

CONTROL = "3d80e74824fd4a80210da0ac261ae1c397be45e3"
FIX = "a2c114c586206106e1ba5d093512c7ea2605db84"
TREE = Path(__file__).resolve().parents[4]
APP = TREE/"build/g01-unified-q4-seed-peers-app-r1"
OLD = TREE/"evidence/g01-unified-q4-prefill-forensics-20261212-r1"
FRONT = TREE.parent/"q4-deepseek41-integration/evidence/qwen-cohort-depth256k-20261205-r1/core-bench.c"
OUT = Path(sys.argv[1]).resolve()
TIMING = sys.argv[2:] == ["--timing"]
DECODE = sys.argv[2:] == ["--decode-waits"]
C8_F32 = DECODE or sys.argv[2:] == ["--c8-f32"]
IO = C8_F32 or sys.argv[2:] == ["--ple-io"]
PLE = IO or sys.argv[2:] == ["--ple"]
if sys.argv[2:] and not (TIMING or PLE):
    raise SystemExit("Expected evidence directory and optional --timing, --ple, --ple-io, --c8-f32 or --decode-waits")
PROGRAM = "synapse-lie-bench"
ENV = dict(os.environ, HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1",
           LD_LIBRARY_PATH=os.pathsep.join(map(str, (
               TREE.parent/"q4-deepseek41-integration/build/model-admission/rocm-headers/lib",
               TREE.parent/"q4-deepseek41-integration/evidence/qwen-ssm-auto-q2-wide-short-20261204-r1/official-libyaml/usr/lib"))))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(name, *args):
    cmd = list(map(str, args))
    (OUT/(name+".argv.json")).write_text(json.dumps(cmd, indent=2)+"\n")
    log = OUT/(name+".log")
    with log.open("xb") as f:
        rc = subprocess.run(cmd, env=ENV, cwd=APP, stdout=f, stderr=subprocess.STDOUT).returncode
    (OUT/(name+".exit")).write_text(str(rc)+"\n")
    if rc:
        raise RuntimeError(log.read_text()[-800:])
    return log


def compile_c(name, target, source, *extra):
    flags = APP/"CMakeFiles"/(target+".dir")/"flags.make"
    parts = [shlex.split(line.split("=", 1)[1]) for line in flags.read_text().splitlines()
             if line.startswith(("C_DEFINES =", "C_INCLUDES =", "C_FLAGS ="))]
    assert len(parts) == 3
    args = [v for part in parts for v in part]
    assert f'-DLIE_BUILD_ID="{CONTROL}"' in args
    obj = OUT/(name+".o")
    run(name, "cc", *(v.replace(CONTROL, FIX) for v in args),
        *extra, "-iquote", TREE/"tools", "-c", source, "-o", obj)
    return obj


assert OUT.parent == TREE/"evidence"
prior = json.loads((OLD/"masked-build-proof.json").read_bytes())
assert sha(FRONT) == prior["source_sha256"]
assert all(sha(OLD/k) == v for k, v in prior["inputs"].items())
assert sha(APP/PROGRAM) == prior["parent_sha256"]
files = ["src/core_owner_schedule.c", "src/core_preparation.c", "src/worker_internal.h"]
assert run("source", "git", "-C", TREE, "diff", "--name-only", CONTROL, FIX, "--", "src", "include",
           "adapters", "kernels", "tools/lie-bench.c").read_text().splitlines() == files
run("delta", "git", "-C", TREE, "diff", "--exit-code", FIX, "--", "src", "include", "adapters", "kernels", "tools/lie-bench.c")
reads = Path(__file__).with_name("ple-intervals.c" if PLE else "owner-policy.c" if TIMING else "reads.c")
shutil.copyfile(reads, OUT/reads.name)
shutil.copyfile(__file__, OUT/"relink-reads.py")
options = ["-DG01_PLE_IO=1"] if IO else []
if DECODE:
    options.append("-DG01_DECODE_WAITS=1")
    for module in ("decode-waits.c", "observer.c"):
        shutil.copyfile(reads.with_name(module), OUT/module)
    waits = compile_c("decode-waits", PROGRAM, OUT/"decode-waits.c", *options)
    counter = compile_c("observer", PROGRAM, OUT/"observer.c", *options)
observer = compile_c(reads.stem, PROGRAM, OUT/reads.name, *options)
objects = [compile_c(Path(f).name, "lie_core", TREE/f) for f in files[:2]]
candidate_core = OUT/"liblie_core.a"
shutil.copyfile(APP/"liblie_core.a", candidate_core)
run("replace", "ar", "rs", candidate_core, *objects)
front = compile_c("cohort", PROGRAM, FRONT)
cli = compile_c("cli", PROGRAM, TREE/"tools/lie-bench.c")
proof = dict(original=prior["binary_sha256"], source_sha256=sha(FRONT),
             original_core=sha(APP/"liblie_core.a"), core=sha(candidate_core),
             sources={f: sha(TREE/f) for f in files}, hip_fatbin_sha256=prior["hip_fatbin_sha256"],
             binaries={}, gpu_run=False)
for arm, rev in (("control", CONTROL), ("candidate", FIX)):
    if PLE and arm == "control":
        continue
    exe = OUT/(PROGRAM if arm == "candidate" else "control-bench")
    args = json.loads((OLD/"link-cohort.argv.json").read_bytes())
    args[args.index("-o")+1] = str(exe)
    if arm == "candidate":
        args[args.index(str(OLD/"core-bench.o"))] = str(front)
        args[args.index("CMakeFiles/synapse-lie-bench.dir/tools/lie-bench.c.o")] = str(cli)
        assert args.count("liblie_core.a") == 2
        args = [str(candidate_core) if x == "liblie_core.a" else x for x in args]
    if PLE:
        wrappers = ["main", "lie_sequence_prefill", "lie_row_stage_copy_finish", "lie_row_reader_wait"]
        if IO:
            wrappers.append("lie_qwen_preparation_submit")
        if DECODE:
            args[args.index(str(OLD/"observer.o"))] = str(counter)
            args.insert(1, str(waits))
            wrappers.extend(["hipStreamSynchronize", "hipEventSynchronize", "hipGraphLaunch",
                             "hipMemcpyAsync", "hipDeviceSynchronize"])
    elif TIMING:
        # Remove every observation wrapper from the retained link line.
        omit = {str(OLD/"intervals.o"), str(OLD/"observer.o")}
        assert omit <= set(args)
        args = [v for v in args if v not in omit and not v.startswith("-Wl,--wrap=")]
        wrappers = ["lie_core_diagnostics_enable"]
    else:
        wrappers = ["main", "lie_qwen_preparation_submit", "lie_qwen_preparation_lookahead"]
    args[1:1] = [str(observer), *["-Wl,--wrap="+k for k in wrappers]]
    if C8_F32:
        import c8_attention
        shutil.copyfile(c8_attention.__file__, OUT/"c8_attention.py")
        proof["attention_probe"] = c8_attention.relink(TREE, OUT, args, run, sha)
    else:
        run(arm+"-link", *args)
    symbols = run(arm+"-symbols", "nm", exe).read_text()
    assert all(" T __wrap_"+k+"\n" in symbols for k in wrappers)
    if PLE:
        if C8_F32:
            assert b"G01_C8_F32 enabled=" in exe.read_bytes()
        # A wrapper definition alone does not establish a call site.
        with subprocess.Popen(["objdump", "-d", exe], stdout=subprocess.PIPE) as disasm:
            calls = {line.split(b"<")[-1].strip() for line in disasm.stdout if b"call" in line and b"<__wrap_" in line}
            assert disasm.wait() == 0
        assert all(("__wrap_"+k+">").encode() in calls for k in wrappers[1:])
    if TIMING:
        assert all("__wrap_"+k+"\n" not in symbols for k in
                   ("lie_core_diagnostics_snapshot", "lie_job_event_drain", "lie_inference_run",
                    "lie_qwen_mtp_split_seeds", "lie_qwen_batch_complete",
                    "lie_qwen_preparation_submit", "lie_qwen_preparation_lookahead"))
        assert b"G01_OWNER cold-exclusive" in exe.read_bytes()
    identity = json.loads(run(arm+"-info", exe, "--build-info").read_bytes())
    assert identity == dict(prior["identity"], build_id=rev)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        image = Path(tmp)/"device.hip"
        run(arm+"-image", "objcopy", "--dump-section", ".hip_fatbin="+str(image),
            exe, Path(tmp)/"copy.elf")
        assert sha(image) == prior["hip_fatbin_sha256"]
    proof["binaries"][arm] = dict(name=exe.name, sha256=sha(exe), identity=identity)
proof["inputs"] = {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.suffix in (".o", ".py", ".c", ".a")}
(OUT/"proof.json").write_text(json.dumps(proof, indent=2)+"\n")
print("Masked identities and HIP images verified", *proof["binaries"])
