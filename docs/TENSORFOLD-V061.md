# Complete TensorFold v0.6.1 reference before conversion

The owner requires the complete original TensorFold recipe to be imported and
checked on dedicated .158 before conversion resumes. This is separate from the
qualified v0.3.6.3 reference and the owned C17/CUDA port. No production numerical
code, ABI or HTTP implementation changes in this increment.

## Complete source identity

| Input | Identity |
| --- | --- |
| Official recipe | `MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, commit `4c0dea8ebe93a1d445d6a716b5a38995ff6e9362` |
| TensorFold v0.6.1 | `ashhart/TensorFold`, commit `17c73e189f5e6a5304cda7ea37f086f9c49b4788` |
| Annotated version tag | `413707409fc9be154735e70116e2fb0fa364eace` |
| Default recipe patch | `0002-flash-next-v061.patch`, SHA-256 `797af1d9df4dbee6e85f59fa2e5989cf9b1b645cdc6b739d17c0ccc064d058d8` |
| Checkpoint | Vontra MLX4/group32, revision `dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`, unchanged read-only model |

[The importer](../tools/import-tensorfold-v061.py) copies **every tracked file**
from both independently fetched official repositories. Original Git blobs,
SHA-256, executable modes and byte identity are checked. All27 recipe files and
814 engine files are included: numerics, scheduler, native SSD reader, model
execution, tests, documentation and notices. The sole default official patch
applies with `--fuzz=0`; its bytes and application log are retained. It changes14
existing files and adds `vision/videos.py`, yielding815 final engine files.
No first-party kernel, sampler, scheduler or forward rewrite is introduced.

Complete manifests: [engine](../third_party/tensorfold-v061-path/manifest.json)
and [recipe](../third_party/tensorfold-v061-recipe/manifest.json). Optional
language patches are imported but not applied in the default baseline.

The v0.6.1 engine is Apache-2.0: its LICENSE, NOTICE, LICENSES and
THIRD_PARTY_NOTICES remain, including older MIT code and bundled components.
The recipe is MIT. Its historical statement about TensorFold's MIT license
does not replace the current engine's Apache notices. First-party code and the
older v0.3.6.3 reference retain their existing licenses.

## Original-path qualification

The original CLI/HTTP server runs directly from the complete imported source.
Profile: five slots,262144 context,int8 KV,SSD PLE,MTP6/confidence0.60,prompt
lookup,thinking,vision,2048-row chunks and zero reserved vision workspace.
Port8000 is inside the private test container. This qualifies original
TensorFold, not LIE's C17 reactive HTTP or owned executor.

The installed image is reused without dependency installation or reference
changes. Sources and model are read-only; private compiler caches and evidence
remain persistent. The exclusive lease and existing fan/firmware monitor cover
builds, requests and retirement. The installed reference stays stopped.
Upstream prepare/start/stop/download/tuning/publication scripts are not run.

The recipe's unchanged benchmark helpers retain each request's physical token
counts, prefix hits, full output IDs, sampling, latency and throughput. Plan:
warmup; five prose/code trials at C1/C2/C4; three fresh random prefill trials at
each approximate8K/16K/32K/64K/128K; full greedy serial/drafted/solo/C5 ID parity
with thinking on/off; original tool/image/195K-needle checks. Loading, warmup,
aggregate throughput and per-request decode remain distinct observations.

The published headline tables do not contain a complete historical request
manifest for every row. Settings alone do not prove exact workload identity.
Compare measured physical counts and reported denominators, with that limit.
Import and patch application pass; GPU qualification is in progress.
Conversion remains on hold until the original path is assessed.

Source capsule `78e78c898d4bf7c9` has849 files; archive SHA-256
`d05fed42cab803dae9cc78db10ab313adb71cf91bb2f26b51fa0916bd61159c9`.
Remote evidence:
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark/evidence/tensorfold-v061-baseline-r1/`.
Failures and actual command exits are retained.
