<!-- SPDX-License-Identifier: MIT -->
# Point UD AR replay

This is an offline check of the original Unsloth UD-Q4_K_XL (four shards)
on gfx1150. Use the retained integrated client at `9e624ce1b` and the
private December 18 evidence directories. No executable is run by replay.

~~~sh
set -eu
p=evidence/g01-point-ud-20261217
d=evidence/g01-point-ud-parity-20261218
for t in tools/qualification/test-point-*.py; do python3 -B "$t"; done
python3 -B tools/qualification/report-g01-point-ud.py --ar-stages \
  "$p-r5" "$d-r2" "$d-r3" "$d-r4"
~~~

The three observer links use `point-ar-frontiers.c` as `count.c`.
R3 adds `point-ar-state.c`, R4 instead adds `point-ar-stages.c`.
Each local directory retains `build.sh`, `link.py`, the frozen manifest,
the supervisor, exit codes, two post-release scans and raw logs.
The compiler uses C17, -O2 and warnings as errors. Control relinking
must reproduce the exact stripped binary first. Require the entire
HIP payload to match, including module order. Keep observers outside
the production build. A fresh GPU run requires separate coordination.

The single diagnostic request per width uses the same physical IDs as
the native samples. The command after the program name is

~~~sh
--suite multi --model "$model" --output "$results" --pp 2048 --tg 128 \
  --warmups 0 --repetitions 1 --users 1,8 --execution reactive --prefill-chunk 2048
~~~

Compare the logits *before* sampling indices 0 through 52, with
index 0 immediately after prefill. Validate all eight peers and compare
each width with its own native outputs. R3 reads typed state on row zero.
R4 observes one eager call at index 31 in C1 and the corresponding batch
in C8. The eager selection is thread-local and must reproduce R2 scores
and native outputs. Residual and mix indices are sub-blocks, two per
layer. Router and expert indices count layers starting at zero. The
first changed observation is the input from the ten routed experts to
the layer 2 epilogue. This boundary includes both projections.
Synchronous copies invalidate timings. Task quality is unmeasured.

R1 failed the ownership check as the worker exited. Its receipt remains
failed. The later supervisor rechecks only a single previously verified
owner disappearing between two views of the devices, with successful
container exit and a fresh clear observation. Preserve both external
checks. The first R4 link also failed the ordered HIP image check and
was never admitted.

## Layer two packed vectors

Append `"$d-r5"` to the replay arguments and use `--ar-vector`.
R5 compiles `point-ar-vector.c` with the unchanged stage probe and
wraps the MMQ adapter's call to `lie_hip_qwen_moe_vector`. The Q2
adapter still references the real function in the temporary link so
the device section remains byte-identical. Unordered local trial
links were discarded. Only the matching link ran.

The gate/up projection takes Q5_K weights (GGUF type 13). Its
80 Q8_1 input blocks match. Inspect the active Q8_1 blocks after
SiLU and packing separately from padding. One of the 200 active
blocks for the Q8_0 down projection differs. Compare C1 and grouped
C8 Q5_K machine instructions in the same Point device object with
`llvm-objdump -d --disassemble-symbols=<symbol>`. The original C1
carry applies the scaled dot then subtracts the scaled minimum.
The original C8 carry subtracts the minimum first. This diagnosis
is specific to the compiled device code on gfx1150.

## Ordered Q5_K on Point

The first carry run extends the score probe to index 127. Use the
unmodified C1 as the reference for each row in the grouped batch.
The pack helper keeps its original seven-argument invocation. The
compile fixture exercises both that invocation and the explicit carry.
Replaying checks every paired vector, full ID stream, final logits and
completed batch count. The diagnostic has no valid throughput.

~~~sh
p=evidence/g01-point-ud-20261217
d=evidence/g01-point-ud-carry-20261218
python3 -B tools/qualification/report-g01-point-ud.py --ar-carry "$p-r5" "$d-r1"
~~~

The executable reports the original base build ID. Bind it to the
separate patch, object, client and plan hashes. The local link script
reconstructs the exact original from its archived object before the
replacement. Use new output paths for rebuilds. The retained evidence
contains linked copies. The device comparison checks all 33 modules.
Within module 23 compare code and descriptors by name. Seven grouped
Q5_K entries change for widths 2–8. IQ2 table references moved in
nine entries. Check all 37 address changes against the corresponding
PC-relative loads. C1, down, prefill and other modules stay unchanged.
The GPU checks cover C1 and C8 only. The intermediate widths have
host dispatch coverage.

## Native repeat

With the same paths, run the following check. It rebuilds the summary
from archived JSONL and compares the observer and native GPU images.
It does not launch a benchmark.

~~~sh
python3 -B tools/qualification/report-g01-point-ud.py --ar-repeat "$p-r5" "$d-r1" "$d-r2"
~~~

The native client runs the December protocol with one warmup, three
timed samples per width, the same PP2048, chunk2048 and TG128 and no
wrapper. Require exact C1 IDs and prefill and decode logit hashes in
every sample. Inspect `remote/measurements.jsonl` for raw nanoseconds
and output IDs, `remote/strong.json` for file digests and the local
`post-check.log` for both independent retirement checks. Each
directory also retains the command, metadata and exit code. The old
C8 token trajectory changes after the split, so attribution of a TG
change to the isolated kernel would require a fixed-token control.

## Dense first block

Run the offline comparison from this checkout.

~~~sh
p=evidence/g01-point-ud-20261217
r=evidence/g01-point-ud-carry-20261218
d=evidence/g01-point-ud-dense-20261218-r1
python3 -B tools/qualification/report-g01-point-ud.py --dense "$p-r5" "$r-r1" "$r-r2" "$d"
~~~

The first three scopes establish the native ordered reference. The
fourth repeats its protocol with the same model, command, image,
host code outside the Point binding and grouped Q5_K object.
Require unchanged measured input IDs, zero cache tokens, one
warmup and three measured repetitions per width. The reviewer
checks the 33 module pairs, original device signatures, all 128
output IDs, both full logits hashes and counters for real batched
decode. Predeclare separate PP and TG ranges. Overlap precludes a
speed attribution. Separate windows cannot resolve small TG effects.
The observed timings belong to a relinked candidate. No task score
or full integration claim follows from a launch or build ID.
