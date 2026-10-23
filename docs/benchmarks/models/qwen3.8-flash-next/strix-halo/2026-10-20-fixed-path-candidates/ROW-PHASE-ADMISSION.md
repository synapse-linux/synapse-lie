<!-- SPDX-License-Identifier: MIT -->
# Phase-aware encoded-row cache admission: qualified private candidate

The [complete original-model comparison through256K](ROW-PHASE-ADMISSION-MODEL256K.md)
is now closed and independently replayed. Results are mixed:whole-curve
PP-1.403%/AR-0.279%,with retained favorable PPcontexts through128K and deeper
regressions. No global default is promoted. The historical CPU/freeze/partial
entries below remain as provenance,including the failed R269observer window.

R268 implements a distinct R02 retention rule. It keeps the existing cache size,
pool size, reads, original encoded BF16 bits and decoding. Only a matching large
prefill gather suppresses publication of newly read3gram rows into the cache.
Every row may still hit an existing cache entry. Small ordinary-AR requests and
nonmatching work continue admitting all row IDs. No production default changes.

This follows the [actual256K critical-path attribution](PREFILL-PREPARED-256K.md):
98.345/98.938%of observed GPU gaps overlap the actual reader wait,whereas the
20MiB CPU copy/DMA each take about1ms. R268 targets only repeated encoded-row
work and cache pollution. It cannot remove first reads or every decompression/
outside-callback wait,and is not sufficient by itself to reach the overall target.

## One changed axis

The exact original metadata places eight2gram heads below row160000374 and
eight3gram heads above it in the320001536-row BF16/160table. Prior history
evidence finds most repeated prompt rows in2gram heads,while sorted replacement
leaves much of the native cache occupied by3gram heads. The prior larger-cache
experiment changed capacity and ownership; this candidate does neither.

The C17 cold-only policy is copied under the existing reader mutex before any
submission. It matches original32768-row requests only when at least1024unique
jobs use the native large-gather route. A worker snapshots the effective row
limit under that mutex. Missed rows above the limit are still read and decoded
normally; only their encoded-cache publication is skipped. No extra lock,
thread,buffer,read reorder,scheduler or numerical kernel is introduced. The
existing cache's nonblocking per-entry ownership and reactive retirement remain.

The private constructor selector restricts the hypothesis to the frozen original
BF16/160buffered geometry,three tickets,automatic pool and native8MiBbudget/
64MiBquota. Other formats,shapes and explicit resource choices preserve their
route. The diagnostic0/1choice is latched at cold creation,not polled in the hot
path. No model-specific policy becomes a global default or public CLI setting.

## Exact256K address simulation, not runtime timing

The saved physical IDs and all128committed ARanchors per point generate exact
current C17 row vectors,independently checked with Python at all128depths. The
first64depth hash also matches the retained128K census. Both simulated policies
use16384slots/5MiBencoded payload; the8MiBrequested budget's native power-of-two
rounding remains unchanged. No future input or model payload is read.

|Serial address metric,all128depths|Native|Phase-aware candidate|Change|
|---|---:|---:|---:|
|Prefill row misses|4,080,624|4,051,571|-0.712%|
|Prefill encoded publications|4,080,624|1,957,071|-52.040%|
|Ordinary-AR row misses|65,052|59,716|-8.203%|
|Encoded payload bytes|5,242,880|5,242,880|unchanged|

These are serial address/admission counts,not measured live cache hits,physical
I/O or a speed prediction. Real32worker completion and busy-slot skips can differ.
The first cold prefill has zero hits under either policy; its candidate AR has
three additional simulated misses. That loss remains in the full table. A small
expected saving is not rejected by a minimum-gain threshold,but still requires
actual timing and guard qualification.
[All256policy/depth cells](ROW-PHASE-ADMISSION-256K-ADDRESS-MODEL.csv).

## Implemented and CPU-qualified

The private policy lives in C17row_reader,shared by the model clients. Normal
builds compile the diagnostic flag to0: before/after machine instructions and
relocations are identical,and no new private symbol exists in that object.
The normal public reader ABI remains2. The private constructor's owned bytes
are5,703,976for both OFF/ON; the additional policy/counters are40bytes compared
with the retained original constructor. No extra encoded payload is allocated.

All32focused CTests pass normally and with ASan/UBSan/LeakSanitizer. They include
eleven direct policy cases plus the actual constructor binding and existing
reader,checked-retirement,cache-first and service-credit contracts. Private
files verify complete output bits and guard regions,colliding low/high keys,
high-row cache lookups,small-request admission,other shapes,duplicate/tail
planning,PREFETCH/DEMAND,concurrent workers,cold-only refusal after completion
or cancellation,quota/zero-cache refusal,short reads,EINTR and I/O errors.
The constructor fixture uses a sparse address space with only a small written
row; it does not allocate,copy or scan a102GBmodel. All files/threads are owned.

Both bench and server private clients link successfully. R223bench is first
reconstructed byte-identically. Only row_reader.c.o changes in the reached
provider and standalone reader archives; all other members and original link
inputs remain unchanged. Actual NgramTable callsites reach the selector,which
calls the C17configure function. The complete HIP fatbin remains byte-identical
to R223 in both clients. Masked build-info/help exits0prove only linkage/CLI;
they are not original-model serving,numerical GPU or performance evidence.

## Remaining model and normal-product gate

The next comparison needs one fresh frozen plan and live ownership checks:
two predeclared full process warmups followed by four original-model C1 AR
ABBA walks at PP2048/chunk2048/TG128through256K,identical physical IDs,YARN2,
RAM0/liveOFF/SSD0 and exact carried-prefix snapshots. Use the same private
binary with0/1policy to isolate admission,stop at the first failed command,
record actual policy,counters,owned memory and all native output vectors.
Keep every slow point,first-cold cost and both signs of PP/AR change.

The private OFF client is an experimental control,not a replacement historical
reference. Normal-product promotion still needs comparison against retained
R223and the shared automatic model-owner policy. No phase/context is admitted
from this address simulation. R269now freezes that comparison after its CPU
guards;GPUadmission and actual timing remain pending.
All16families and the PP/ordinary-AR targets remain open;MTP stays paused.

[Portable census,full checks,actual callsites,build inputs and qualified C17source](../../../../../development/validation/qwen-row-phase-admission-cpu-2026-10-23.json).
Raw local evidence:`evidence/q2-ar-prefill-recovery-20261019/r268-row-phase-admission/`.
No remote model/GPU work,build,installation,tuning,foreign cleanup or future grant
occurs in this CPU block. Standing original-FD/GLM-off waivers remain unchanged.

R269also prepares the same private benchmark with the unchanged,previously
qualified HSA image bridge after main returns. A tiny C17delegate bypasses the
phase observer entirely; no hot clock,marker,dependency probe or additional
GPU synchronization is linked. The actual numerical module stays identical.
Four CPU forwarding/refusal checks and masked build-info pass. The first local
link failure1(missing library search path) remains; the corrected link passes
without any remote stage. Actual loaded-model images still require the future
window. [Exact build and retained failure](../../../../../development/validation/qwen-row-phase-admission-model-build-2026-10-23.json).

[R269frozen plan and complete CPU gates](../../../../../development/validation/qwen-row-phase-admission-model256k-plan-2026-10-23.json):
SHA256`5766bcd2bb27363348d3b96600e8ca9149a51e63e1013c110584f44fab16ada8`.
All128output vectors are guarded,including terminal snapshot omission and
nonterminal captures. Both model modes,actual frozen stage permissions/hashes,
failed exits and wrapper refusal paths pass on CPU. This remains a frozen scope,
not a model performance result,normal promotion or future grant.

## Partial model result and observer failure

The two full256Kprocess warmups and control-a each finish128frontiers with
model/wrapper/frozen case-review exit0. After control-a,the keeper encounters
BrokenPipeError while publishing progress to its disconnected observer. The
remaining candidate-a/candidate-b/control-b are unstarted. Original strong and
release stay failed; the local launcher/driver exit codes are unknown. The
collector exits1on its absent launcher receipt,after inventory/external checks.
No complete ABBA timing result or new historical reference is claimed.

A separate read-only replay of the exact frozen per-case reviewer passes over
all384saved jobs and55verified hashes,including complete native output vectors,
loaded images,policy and ownership. Two external own-PID/group scans and KFD
are empty; model metadata,boot and exact release tail match. No model rerun
repairs this evidence. Original failure receipts remain unchanged.

The two declared warmups show actual whole-reader hits212295to246683 and
readcalls4145682to4111294(-0.82949%). Publications fall4145680to2016793
(-51.35194%),with identical5703976Bowned and6490408Bpeak. Actual IOerrors/
cancelled/active/ready/output are0. These are mechanism/resource observations,
not phase-specific hit rates or a speed claim. Warmup time is not promoted to
measured PP/AR performance.

The qualification-only progress journal is now CPU-tested against lost console
receivers without concealing actual child failures or authoritative journal
errors. Completing the missing measured arms now has a
[frozen R270continuation](../../../../../development/validation/qwen-row-phase-admission-model256k-continuation-plan-2026-10-23.json):
the journal is integrated,5owner-main CPU fixtures/50scope and55combined-review
refusals pass. Fresh live admission passes at14:50:58UTC;candidate-a completes
all128frontiers/model0/wrapper0/case-review0 and candidate-b is running.
Control-b,combined review and closure remain pending,with the observation gap
explicit and prior failed receipts preserved. Normal
R223and the numerical module stay unchanged; MTPoptimizationpaused.
[Complete partial result and actual closure](../../../../../development/validation/qwen-row-phase-admission-model256k-partial-2026-10-23.json).

The independent [R271slot-address audit](ROW-CACHE-SLOT.md) retains every
positive/negative serial cell for three different hash mappings through256K.
It neither changes this retention experiment nor establishes live cache hits
or performance. Small favorable address counts remain unqualified candidates.
