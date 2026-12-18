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
