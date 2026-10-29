<!-- SPDX-License-Identifier: MIT -->
# Full original-code Q2 pack/cold/resident qualifier — R550

Status: client built over exact R549 numerical objects;local readers and build
gates pass. Actual GPU pack/matrix numerics,graphs,loaded images,timing and
closure remain unverified. R509/R520 selected;MTP paused,no speed/quality claim.

The shared Q2 fixture retains the original33full pairs/1056encoded FP64
witnesses,sparse/non-padded tails,zero-input case,three changed-input graph
replays and every warm/slow resident sample. The entire original full-array/
guard/FP64 body is extracted byte-exact into one shared helper;resident and
cold paths call that same helper. The original Python archive/numeric helpers
remain exact. The reader adds only an explicit actual-argument callback for
different source/mirror weight pointers;default behavior restores byte-exact.
Observed values are not rewritten before checking.

Additional full pack archive contains three source+mirror pairs,each330301472B
per side including guards:original,code-bit-changed,original. All raw original
and mirror bytes,including final K padding,are compared;the independent CPU
reader checks a separate byte-transpose oracle. GPU source mutation/restore,
all guards and six invalid pack views must pass. Original model payload is
never involved. This archive adds1981808832uncompressed bytes.

The pack-only graph captures one node and replays three source states. The
matrix graph is native -> pack -> candidate,three nodes/two exact edges.
Both actual pack nodes must bind the same two original/mirror addresses,grid
10240/block256,no dynamic LDS,and the pinned pack function. Both matrix
nodes retain all12borrowed arguments and original geometry. The two whole
loaded modules remain independently observed;no inferred launch from a plan.

The original resident timing remains two conditioning/eight timed operators,
two warm/six balanced pairs for uniform and sparse routes. New timing adds
pack alone and complete pack+consumer cold versus native,with the same two
conditioning/eight repeats and warm/balanced orders. Each of16cold samples
saves the complete output pair plus32encoded FP64 witnesses(512total),using
the same proof helper. Cold operands/weights/RNG witness rows must match the
resident lineage. Every sample,including slow samples and warmups,is retained.
Preparation is timed and memory charged,no free mirror or future-input setup.

Both numerical objects are reused without shader rebuild;the final binary
contains exactly the same two whole images. Five CTest reader groups pass,
including original old protocols and corruption/argument/graph/cold controls.
Five wrong builds refuse. A fresh legacy compact-code client also compiles
and its masked build-info passes over unchanged historical numerical objects;
no historical accepted executable is rebuilt or replaced. Two intermediate
new-reader negative-control failures remain:typed nested geometry and missing
pack scope were tightened before any GPU execution. Small synthetic tests
are visibly CPU-only and cannot substitute for the actual full archives.

GPU visibility masked,nice10/max2jobs,local peak80.375C/98. R549 retains its
normal/ASan/UBSan/LSan source/entry gates;this block makes no new real-device
fault/lifetime claim. No .157 command,admission,model read,FD/lease/waiter/
reservation or future grant occurs. Next freeze one bounded window with fresh
boot/registry/KFD/model-stat/RAM/disk/CPU gates,actual numeric/graph/image
review,owned strong closure/release and external checks. R548 is latest
actual release,no current remote-idle claim. Broader P03/2300PP/37AR remain.
