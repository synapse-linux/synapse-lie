<!-- SPDX-License-Identifier: MIT -->
# Complete deferred HC chain qualifier — R541

Status: local GPU-masked client/CPU qualification complete. No GPU arrays,
model inference, operator timing or default admission yet. R509 and its R520
full256K curve remain selected; MTP remains paused.

## Actual selected chain, not a mixer-only surrogate

The ordinary2048-row deferred route consumes the selected MoE issue-fence
producer, including next F32 injection on its input allocation, then original
F16 down/SiLU and native or private R540 up/mix. The producer prepares injection
for the adjacent mixer, so no duplicate injection launch is added. The same
public C17 producer selector and original down entry are called in both arms;
only the final mixer changes. On an enqueue error, no consumer/retry runs.
This follows retained `Executor::CombinePrepared`/`HcMixPrepared`, current owned
HC enqueues and the C17 inject-ready boundary. It is not the normalized Q8-view
R436 route or a retry of its old parallel mixer.

The complete fixture preserves three actual reuse relationships:

* Producer injection input and next output use the same allocation.
* Down consumes the producer's full normalized F16 arena; mixer writes only
  its mixed-row prefix. The complete arena, including untouched tail, is saved.
* Low F16 occupies the HC-gate prefix; scales live at byte offset2621440,
  beyond its inactive gap. Actual guarded subviews and the whole physical
  backing are saved; no synthetic prefix guard replaces active state.

The first prepared client used separate low/scales allocations. Before GPU,
source reconciliation identified the shared backing; the corrected client
validates the exact offset, rejects other loans in the gap and retains that
entire physical arena. Initial local binaries/specification remain evidence.
No production algorithm or numerical object is changed by this fixture repair.

## Exact compiled objects and meaningful CPU gates

Reuse R540 `candidate.o` verbatim and extract the selected down/activation/Q8
helper objects from R509's model archive. No numerical shader is recompiled.
All four complete linked images and all37contained function/metadata records
match the audited inputs. The three actual selected functions and the private
mixer have separately pinned full function extents and symbols. Runtime must
still bind actual graph functions/arguments and loaded storage.

Five final CTests pass: C17 argument/loan checks in normal and ASan/UBSan/LSan
modes, six new strict reader methods, and both unchanged numerical-oracle test
suites. Each C17 execution rejects241wrong cases and validates37arguments per
chain. Python tests reject missing arrays with real CLIexit1, argument/type/
span/graph errors, corrupt bytes/guards, missing warmups and nonfinite times;
all slow samples remain. Five wrong CMake configurations refuse (architecture,
relative object, incorrect/short digest, incorrect symbol). Local peak80.875C,
GPU masked,nice10,max2jobs. No installation or remote command occurred.

Preserved local failures: first compile1needed the existing down declaration's
feature macro; next CTest8found NumPy absent in Python3.11. Use the already
installed system Python/NumPy and complete the tests. No dependency installed,
no numerical recompilation. A zero-test discovery invocation is explicitly
unqualified; direct CTest scripts execute six actual reader tests. Raw failed
compiler logs retain exact bytes and have base64 committed copies when their
trailing spaces would fail source whitespace checks.

## Frozen numerical/timing requirements for the next GPU scope

Planned archive `LIEHCR03`:34records,272full GPU pairs (including two actual
borrowed subviews and their full HC-gate backing),3128FP64summaries,272bit
corruptions and612common-mode wrong-value controls. Reconstruct normalized F32
only as an independently labelled CPU proof; check every retained F16 tail,
mixed prefix and low-rank rounding. Keep original producer scale/injection
and mixer FP64 helpers; down uses its established FP64 bound. Full archive
uncompressed size10450453528bytes. No original model payload is read.

Three actual graphs must expose24nodes/296arguments/21edges. Changed inputs
replay three times;12invalid enqueues must modify no output. Timing uses three
distinct banks,8conditioning graph replays then32timed replays per arm, in eight
balanced AB/BA rounds (two warm,six measured). Each timed graph contains three
complete chains:24conditioning and96timed chain calls. Save every output after
every warm/measured pair and compare with retained deterministic continuations.

The existing image observer's generic roles map `parent` to the combined HC
image (selected producer plus both mixers), and `candidate` to unchanged down.
These are module labels, not two independent variant modules. Both complete
loaded images and padding must match; all three executed stages are covered.
Activation/Q8 helper images are linked unchanged but are not stages of this
chain. Runtime qualification and independent saved-array replay remain open.
A benefit still needs actual shared bench/server caller delivery and canonical
PP2048/TG128 model comparison through256K with ordinary-AR guards. Static
preparation establishes neither2300PP/37ARnor a broader P05family closure.
