<!-- SPDX-License-Identifier: MIT -->
# Local artifact retention

The owner authorized removing unused or recreatable local artifacts on
2026-10-07. Cleanup applies only to `antirez-compat-audit`; the .157 host,
DS4, model files and other worktrees are unchanged. The worktree decreases
from approximately54.8GiB to19.0GiB, counting hard-linked files once.
This is the local `du` accounting, not exclusive Btrfs storage usage.

664 transport archives were removed only after every contained payload
matched its extracted copy by SHA-256. The payloads, reports, failures and
actual command exits remain. Historical transport-container hashes remain
in their original receipts; rebuilding a gzip container is not promised to
reproduce its original compressed bytes. Do not reinterpret container absence
as loss of its verified payload or change historical qualification results.

55 generated CMake directories were removed. All98 saved executables and
static archives remain byte-exact, including the qualified MMQ archive and
current/control servers. A future rebuild can regenerate intermediates from
the retained recipes; existing model references do not require a rebuild.

246 inactive source snapshots are recoverable from verified source capsules;
current provider/core sources remain expanded.231 assembly/profile files are
stored with lossless compression. The source and diagnostic indexes preserve
original paths, fingerprints and hashes. Recovery refuses existing targets:

```sh
python3 tools/restore-q2-retained-artifact.py .deps/gufo-base
python3 tools/restore-q2-retained-artifact.py evidence/q2-producer-q8-preparation/down-rolled.s
```

Each restored source is checked against its complete file fingerprint. Each
diagnostic is checked against its original byte hash. Round trips succeeded
for an existing source capsule, a newly compacted source and a diagnostic.
Restore a compacted file before running an old analysis that requires its
original uncompressed pathname.

4521 identical numerical files now use hard links to share immutable data.
Every original path and byte hash is preserved. These are frozen evidence:
create a separate copy when deriving a modified input or output. Original
per-path modification times and the sharing map are retained in the cleanup
journal; inference timings continue to come from the original command data.

Final verification checks18423 transport-payload file instances,98 retained
executables/archives,208 recovery capsules and231 compressed diagnostics.
The original full-prefill128K reference is exact. Source/kernel/model formats,
benchmark contracts and model measurements are unchanged by this maintenance.

The remaining space retains source capsules, unique numerical evidence,
qualified executables, original command logs and active development inputs.
Git commits retain tracked source, patches, recipes, reports and recovery
indexes; ignored binary/raw artifacts are stored separately in this worktree.
New trials should collect files directly and avoid retaining a second transport
archive after payload verification.

[Cleanup receipt](../config/worktree-cleanup-20261007.json),
[source recovery index](../config/q2-retained-source-index.json),
[diagnostic recovery index](../config/q2-compacted-diagnostics-index.json).


## 2026-10-24 — current refactor worktree row-storage products

This entry applies to `worktrees/refactor-core-integration`, independently of
its older cleanup history above. Retain the current normal products and their
build/qualification receipts:

- `build/q2-shared-row-storage-r310/synapse-lie-bench`, SHA256
  `970a6faf8ccffa6a85040bce4195c9ef24d61bbd74e2761c6140cd6ecff3cc43`.
- `build/q2-shared-row-storage-r310/synapse-lie-server`, SHA256
  `89d11a2878df87aea24a8deda9132af5b361ead6cf76b6ee8aa6cf673a2201fe`.
- The captured benchmark sibling, SHA256
  `a6d6022c59414568c9cabcb44d3a6eee688661d710fe736adcdaac2ca2e5ca6c`,
  plus R310 source/object/build receipts and R306/R311/R312/R313 raw outcomes.

The protected historical1570 reference remains
`build/refactor-phase4-product-20261015/synapse-lie-bench`, SHA256
`ef4c69f416e445b2df7b9f13e5abb0e4a06f53e4cdc4777eb24ebbbe8f0ee48e`.
No historical binary, model or qualified evidence is removed by this update.
The initial95.368GiB normal encoded-row backing and separate R303 proof copy
were retained through the complete creation/reuse qualification. The owner's
later no-duplication direction is now qualified: R314 prepares the original
ngram range in place with identical full-GGUF hash, and R315 completes all128
direct-original frontiers, exact CPU replay and external retirement.
Only those two now-redundant102400491520-byte LIE-generated payloads are then
removed, plus the small cache receipt/lock and empty cache entry. Their original
identities/hashes and the explicit retirement receipt remain in the
[model and cleanup record](development/validation/qwen-direct-original-row-storage-model256k-2026-10-24.json). No original model,
historical/current executable, command log, output vector, failure or source
receipt is removed. The encoded-row cache root is empty; no new payload is
required for this prepared original. Delayed Btrfs extent reclamation is
reported separately from deleted logical bytes.
