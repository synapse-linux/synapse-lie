<!-- SPDX-License-Identifier: MIT -->
# Original GPU convolution/PLE window commit

`lie_cuda_window_shift` translates the complete TensorFold `_shift_windows`
copy/select/barrier/store operation into an additive CUDA helper with a C17
contract. It is independent of HTTP and model-family code; both convolution
and PLE tail history can use it. **The selected model does not use it yet.**

The source is `qwen4_exp/cuda/forward.py` at TensorFold pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, complete-file SHA256
`f0c89a55f101cac9491c2f948be701003e003e343642b70686f463d60639a28a`.
The numerical translation carries `MIT AND Apache-2.0`; the unchanged upstream
LICENSE/NOTICE remain in `third_party/tensorfold-v061-path`. Checked contracts,
wrappers and fixtures are first-party MIT. Torch/Triton/NumPy are used only in
the private original-device comparison, with no new production dependency.

## Numerical operation and loans

For context `s`, layer `l` and tap `j`, the window receives the BF16 word at
`kept[s] + j` in the concatenation of its old window and accepted projection
prefix. A zero accepted count preserves every window word. No floating-point
arithmetic or rounding is introduced. All old/new loads finish before any
in-place store within their channel block.

The original block has 256 channels and four warps. The padded tap count is
the next power of two; this entry admits 1–32 taps. Channels must be divisible
by 256 because the original kernel has no channel-tail mask. Layer and row
pitches are explicit, in BF16 elements, preserving sliced original projections.
The planner calculates exact used prefixes and refuses overflow before CUDA
access. A prepared launch must have the required grid/block limits and belong
to the current device; null, legacy-default and per-thread-default streams refuse.

| Loan | Contract |
| --- | --- |
| NEW | Immutable BF16 projection, explicit row/layer pitch and bounded maximum rows |
| TABLE | Immutable DEVICE I64 `[layers, streams]`, pointing to each mutable window |
| COUNTS / STARTS | Immutable DEVICE I32 accepted counts and global segment starts |
| Window descriptors | Immutable HOST span array, layer-major order; each actual window is mutable BF16 `[taps, channels]` |
| Kept / starts witnesses | Immutable HOST I32 arrays matching the sealed device controls |
| Guard | Optional immutable, independent DEVICE U32 `[1]`; nonzero suppresses operand/table/state reads and writes |

Starts partition all projection rows into nonempty context segments; each
accepted count lies within its segment. Mutable windows are mutually disjoint
and independent of all source/table/control/HOST loans. Size outputs and guard
storage must also be independent. Refusals preserve size outputs. Validation
reads only HOST metadata; the owner remains responsible for sealing matching
DEVICE tables and freezing their contents through actual event completion/drain.

The helper allocates no buffer, event, worker or stream. Enqueue success means
submission. The [C17 cycle](CUDA-GDN-CYCLE.md) can supply retained projection,
convolution table, STARTS and privately frozen counts after `accept_begin`.
The caller must enqueue this numerical commit on the same borrowed stream,
retain all operands, then use the actual commit completion frontier before
publishing acceptance. A partially submitted in-place commit is never rolled
back or retried as an ordinary cancelled round.

## Qualification scope

Seven focused CTests pass in GCC Debug, Clang Release and local ASan/UBSan;
strict C17 and public C++17 syntax checks pass. The new CPU fixture covers 36
metadata geometries and 927 unchanged-size refusals. Those checks execute no
model arithmetic or GPU kernel. Local LSan is disabled for the editing host;
the dedicated ARM64 fixture enables LSan.

Dedicated `.158` capsule `a6afa8490362bf21` builds the actual SM121 helper and
passes ordinary/ASan-UBSan-LSan ARM64 contracts. All eight campaign arms and
the controller finish with exit 0. Ordinary GPU execution and each of memcheck,
initcheck, racecheck and synccheck pass 19 geometries, 475 controls and 2850
complete fields. Their 12,483,114,600-byte accounting includes complete window
equality plus repeated projection/control immutability checks. All CUDA
sanitizer summaries show zero errors; racecheck also shows zero warnings.
The numerical library SHA256 is
`6befb88c3b709469ece29286b71f704c931f968ce7ce5c0c94f2b3a70240bf33`.

The reference executes the unchanged original `_shift_windows` and
`shift_windows` function ASTs/decorators on GPU, after pin/file-hash checks.
Geometries include GDN channels/projection widths 5120/8240 and 10240/16480,
three-tap history; 10240-channel nine-tap PLE history; one/two/36 layers;
one/three contexts; one/33/65/2048 projection rows; and generic padded taps
1/2/4/7/16/31/32. Five accepted-prefix policies cover zero, one, length-minus-one,
full and mixed prefixes. Each runs ordinary, zero/nonzero guard and two graph
replay modes, with complete window comparison and unchanged projection/table/
count/start/guard checks. Graph modes replay twice with same-stream resets.
The reference is skipped by the test facade for immutable nonzero suppression.
Finite BF16 fixture words use the documented 4096-word integer pattern.

Complete compared windows and initial projection/window witnesses are retained
as compressed raw bytes with per-member SHA256. These are operator chunks;
2048 rows do not establish a full-model context or performance benchmark.
The C17 cycle's real GPU ownership/fault/drain gate, selected-model acceptance,
PLE/KV/history publication, original prefill/decode transitions and complete
model numerical/performance gates remain open. No PP/TG, reactive acceleration,
memory-fit or complete conversion acceptance follows from this helper proof.

Collection capsule `2c8d381400e492cb` verifies all 2565 compressed raw members
and 2605 total evidence files under a fresh lease, then an independent
postflight repeats those checks and verifies 37 recorded process identities
absent. Eight owned containers are removed. The original sources and 65
preceding artifacts remain unchanged, reference STOP/full configuration and
free GPU verify, and the persistent lease retains device 66306/inode 35395086.
No reference restart, model payload/hash/conversion, installation, tuning,
foreign signal or other-worktree action occurs.

The archive is downloaded and independently validated locally: every member
hash and complete compressed witness is checked, including equality across
all five controls and unchanged zero-accept/suppressed windows. This verifies
6,575,836,640 decompressed witness bytes. The equal-window archive represents
the complete pair already compared on GPU; it stores that equal raw field once.
Two tiny opaque-byte CPU controls and 13 corruption refusals qualify the new
gzip/archive parser separately. No CPU numerical model reference is introduced.
[Source-bound receipt](benchmarks/2026-10-05/window-shift/qualification.json).
