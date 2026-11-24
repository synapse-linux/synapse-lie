<!-- SPDX-License-Identifier: MIT -->
# Original-model row service and decompression through128K

The current original-Qwen-Q2 diagnostic directly observes substantial Btrfs
decompression work while PLE readers wait. Matching callback intervals cover
74.170% and70.827% of summed reader-service intervals in two separate walks.
The host copies total about73–74ms per64points, while read service totals
34.177 and69.902seconds. This identifies an important work/delivery boundary;
it is not a measured optimization or proof that every stall is decompression.

All192original-model jobs, frozen review, identical independent saved-data CPU
replay,58artifact hashes and external retirement/release pass. NormalR223 and
all numerical functions remain unchanged. MTP optimization remains paused.

## Exact scope

The selected normal R223 numerical module is linked unchanged into a separate
read-service observer. Full HIP module SHA256 is
`dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`;
actual read/decode worker callsites reach the existing qualified observers.
No numerical compilation, weight change or precision conversion occurs.

Three sequential `synapse-lie-bench --suite corpus-walk-core` walks use original
physical2K..128K in2048steps, PP2048, C1ordinaryAR/TG1, ctx262273/YaRN2,
RAM0/liveOFF/SSD0 and the unchanged exact prefix-snapshot route. All64physical
input prefixes and every single output-ID witness match per walk. TG1 and
per-call instrumentation make these **diagnostic timings**, not ordinary
TG128throughput or task-quality qualification. No new t/s result follows.

`decomp-a` and `decomp-b` also observe the actual `zstd_decompress_bio` callback
with root-qualified CO-RE metadata. Admission requires original inode3116203,
superblock device34, Btrfs root257 and the frozen PLE byte interval. The middle
`observer` walk captures read service without callback instrumentation. Its
callback fields are unobserved/null, not zero. The processes have evolving
file-page histories, so their differences do not isolate observer overhead.

R240 first qualifies the same observer binaries and v2 protocol on private
compressed target/decoy files:16selected callbacks,12complete1MiBread checks,
warm/foreign-inode exclusion, wrong-device/wrong-root empty controls and
independent program/link retirement. An empty capture exits1, never PASS.

## Every depth and the measured interval partition

[All192points and reader/callback metrics](DECOMPRESSION-SERVICE-128K.csv).
Different depths contain different next corpus chunks, not64repetitions.
Callback-union coverage below includes any callback interval overlapping the
same-file read frame. CPU sums include only callbacks wholly contained in it;
crossing events are retained without prorating their CPU time.

|Walk|Reader service total s|Callback interval union s|Service outside callback intervals s|Wholly contained callback scheduled-CPU sum s|Host copy total s|
|---|---:|---:|---:|---:|---:|
|decomp-a|34.177|25.349|8.828|38.757|0.073|
|observer|40.910|unobserved|unobserved|unobserved|0.074|
|decomp-b|69.902|49.510|20.392|76.210|0.074|

The callback CPU sums can exceed reader wall time because workers run in
parallel. They are not subtracted from wall time. For each point the separate
wall equation closes:

```text
reader_service = callback_interval_union + service_outside_callback_intervals
```

|Context|A reader service ms|A callback union ms|A outside ms|B reader service ms|B callback union ms|B outside ms|
|---|---:|---:|---:|---:|---:|---:|
|2K|981.127|774.772|206.354|1352.078|676.191|675.887|
|8K|656.746|484.996|171.749|733.971|467.919|266.052|
|16K|557.066|414.470|142.596|725.017|483.713|241.304|
|32K|477.289|355.046|122.243|566.162|414.898|151.264|
|64K|442.644|331.733|110.911|1168.762|855.454|313.308|
|96K|491.498|319.461|172.038|1456.931|1087.791|369.140|
|128K|558.049|413.912|144.137|773.587|580.358|193.230|

At2K, B has fewer callback CPU-seconds but longer reader service than A.
Its additional outside-callback interval is therefore material; a blanket
"all delays are zstd" explanation is contradicted by the retained data.

The captures contain506044/989163events, with0lost/map/read/clock/nesting/
switch errors and all frames drained before link closure. Of these,
505504/988888callbacks are wholly inside read frames. Nine/ten crossing
associations and540/275not-wholly-assigned events remain in the complete raw
review; they are not silently discarded or attributed to the nearest request.

![All diagnostic points and separate interval/callback CPU scopes](DECOMPRESSION-SERVICE-128K.svg)

## Interpretation and next intervention

Scheduled callback CPU-seconds divided by the callback interval union are
1.529/1.539 on these walks. This observes limited effective overlap for this
callback family despite32issued reader workers; it does not establish a
kernel worker-pool limit or justify host/workqueue tuning. Callback off-CPU
sums are small. Scheduler-derived residency still includes probe/interrupt
work and the inclusive page reconstruction, not just zstd arithmetic cycles.

Initial block service, workspace acquisition, reclaim and other work outside
the callback remain unassigned. Logical BIO request bytes are not physical
device traffic or the complete decompressed extent size; no SSD/DRAM ceiling
or physical-bandwidth claim is made. Instrumentation and evolving page history
prevent using these walks as a causal throughput comparison.

The next useful R02 intervention is a bounded lossless way to avoid repeated
encoded-row/decompression work, with actual memory/allocation/interference
costs and current-model timing. Initial cold-file rows and previously seen
rows must stay distinct. The old8MiBcache-first and32MiBbudget experiments
are retained evidence, not a justification to repeat them or an exclusion of
every different history/capacity design. Do not prewarm known future benchmark
input outside measured work or modify the original compressed model. Dominant
GPU P01/P05/P07 work and ordinary-AR/model-admission gates remain in scope;
this diagnostic closes none of the16families or2300PP/37AR objectives.

## Failures, independent replay and closure

R240 r1 collector exits2 before attachment because the private wrapper spells
`--root_id`; corrected r2 uses `--root-id` and passes. R241 exits1 before
admission because an inherited extra preflight names an unstaged executable.
Both original failures and staged artifacts remain. R242 fixes that inventory
reference only, preserving the numerical module and diagnostic scope. Its
actual stage modes, five malformed-stage controls, missing-preflight-reference
rejection and crossing/overlap ledgers pass on CPU.

The first local CPU replay fails solely on an incorrect local runtime alias.
Correcting that alias preserves the original remote path spellings and every
unchanged frozen reviewer check. The complete replay then matches the remote
review exactly; no GPU command is repeated and no gate is removed.

Frozen R242 plan
`089c54e1eb6361a6b98defa420c318190381e74f3483cf0eaad614686b2e81fc`;
strong closure
`95775309e0ac59a84b7cf308a1738761caa8bbc20640aade2f12041660824202`;
release
`a4883b46c69c04c6819a065d478b4855349309e6e2301c5f7048ef732384025e`
at21:08:01.594373UTC. CPU/GPU peaks81.875/84C stay inside the frozen100C
CPU boundary. Two external scans verify owned PID/start/groups, six exact
program IDs and six link IDs absent; KFD empty, model metadata/boot and registry
receipts match. Ports are outside the scope. Original-FD/GLM-off waivers apply,
without held/released-lock claims. No owned job, probe, waiter, reservation or
future grant remains. No model mutation/hash, global cache eviction, remote
build/install/tuning or foreign cleanup occurs.

[Portable full-depth result, inventory, failures and external closure](../../../../../development/validation/qwen-decompression-service128k-2026-10-22.json).
