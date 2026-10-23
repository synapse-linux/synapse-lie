<!-- SPDX-License-Identifier: MIT -->
# Bounded PLE read grouping: complete address audit through256K

This CPU-only R02audit prices whether nearby encoded rows offer a large
read-grouping opportunity inside the existing eight-job worker batch. It uses
all128original physical suffix chunks,PP2048,2K..256K. The actual retained
C17index planner and an independent Python calculation match every row and
the complete R268128K/256Kvector hashes. All128unique-row counts match the
retained census. No model payload or GPU is read,source/default changed,or
tokens/s measured. This is separate from pending R280model qualification.

The current reader already sorts large unique gathers and hands at most
eight jobs to a worker. Its existing scratch allocation is8192bytes. Three
lossless geometric plans preserve that batch boundary and output row order:
merge only consecutive rows with no expanded bytes,or merge sorted spans
bounded by4096/8192bytes including holes. This audit does not implement them.

|Cold address plan,all2K..256K|Fewer planned calls|Returned byte multiplier|
|:--|--:|--:|
|Consecutive rows only|0.009229%|1.000000|
|Span<=4096bytes|0.098637%|1.004998|
|Span<=8192bytes|0.213436%|1.024450|

The128Kpoint has32032unique rows; the8KiBspan plan removes80planned calls
(0.249750%)while increasing returned bytes2.997003%. At256K,31808unique
rows become31726planned calls(0.257797%)with3.077842%more returned bytes.
The adjacent-row-only saving is two calls at each of these points. All tiny
positive cells remain in the data; their size is not treated as a correctness
or performance rejection. These counts alone do not admit a variant.

Only26.688255%of256K's requested unique rows occurred in earlier prompt
chunks,versus18.693806%at128K. This extends the earlier128Kfinding:keeping
previously requested encoded rows cannot remove the majority of first logical
requests. It does not establish current filesystem residency,physical I/O,
cache misses,task quality or a bandwidth ceiling.

The128Kchunk touches33993geometric4KiBpages and31458geometric128KiBbins;
256Ktouches33750/31212. Row addresses use the original absolute tensor offset,
including rows straddling boundaries. These bins are not FIEMAP extent
observations or bytes actually read/decompressed. Do not multiply them into
claimed device traffic or conflate removed calls with saved service time.

The address model omits actual encoded-cache hits,short reads,EINTR,worker
completion order and busy-slot races. In particular,nearby rows served by the
same filesystem page need not incur independent storage work. A small reduction
in calls can have a different timing effect. The result does not replace the
current read-service attribution or justify a new unmeasured global grouping
policy. Larger first-cold/delivery work remains the R02priority; a narrower
grouping candidate needs its own byte/CPU/lifetime/PP/ordinaryAR qualification.

All128CSVrecords and all four range summaries are checked against the saved
integer records. The pure asymmetric controls cover holes,exact adjacency,
eight-job boundaries,empty input and disjoint spans. The CPUaudit exits0,
peak85.375Cunder98C,nice10,GPUmasked,maximum resident333.766MiB. No dependency
installation,model conversion/hash,remote build,tuning,cache eviction or
foreign cleanup occurs. MTPoptimization remains paused;all16families and
2300PP/37AR objectives remain open.

[All128address comparisons](ROW-READ-GROUPING.csv),
[exact input hashes,source,CPUexit and checks](../../../../../development/validation/qwen-row-read-grouping-address-audit-2026-10-24.json).
