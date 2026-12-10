<!-- SPDX-License-Identifier: MIT -->
# Synapse LIE development roadmap

[Requirements and acceptance](ECO-REQUIREMENTS.md) · [Source registry](ECO-SOURCES.md) ·
[Milestone contracts and activation commands](ECO-MILESTONES.md) ·
[Evidence and progress](../PROGRESS.md)

This index integrates the December 8, 2026 ECO snapshot and the December 10
owner decisions. Each ECO ID resolves to a requirement, evidence gap, sources,
dependencies and acceptance criteria. The milestone order is a planning aid.
Follow the actual dependencies and obtain the corresponding owner activation
for each milestone. P00 records the plan. It does not qualify an implementation.

## Current work / Resume here

| Field | Verified state at P00 |
| --- | --- |
| Next ID and expected result | G01.A / ECO-P0-01. Match the first 2K Halo Q2 AR point across the November 29 build, the December 5 release build and the actual candidate, then establish whether the published PP drop persists under repeated controls. |
| Exit gate | Record both original binary/source identities and receipts, matched model/input/timer/dispatch and controls establishing repeat variability. Close G01 only on the separate [full contract](ECO-MILESTONES.md#g01d--qualification-and-reporting). |
| Documentation branch and worktree | `feature/eco-p00-roadmap` in `worktrees/eco-p00-roadmap`, based on local `develop` at `cec2086cbe439bb87bfbb957100b1a3b3da8781e`. Read the current HEAD on resumption. Technical work should use its own feature worktree and a verified implementation base. |
| Last checked release source and binaries | Source reference `master@34b186381e27c945fa8db5e2522749593139c013`. November 29 historical C1 bench `a1302784fea8fcf1bf32a6513b12fe52443887b9987cb502c1fc6e5e52bd7c0b`; December 5 C1 bench `b0450556c335fd2fbc7a3066e2f0c294568f96c7954dd2d77b50d236b9b43cf2`. These are receipt hashes. Source-to-binary reconstruction remains a G01 task. P00 ran no model test and has no new tested code SHA. |
| Unverified changes and concurrent work | Initial `feature/initial-runtime` checkout contained untracked work. The Halo `feature/q4-deepseek41-integration` and cross-platform `feature/antirez-q2-q4-cross-platform` worktrees contained existing diffs. `feature/spark-phase-specialization` and the agent checkpoint branches are separate lines of work. Check clean/dirty state and ancestry again before using any candidate. |
| Comparison, logs and negative results | No comparison running from P00. See [retained results](#evidence-and-open-conflicts), [first comparison](#first-p0-comparison) and the December release's per-frontier CSV/receipts. Retained PP drops, output drift and scheduler interleaving remain in scope. |
| Resources and blockers | P00 acquired no GPU reservations or processes. Remote runtime state, ownership and retained binary availability are unverified. Find and hash the small saved binaries and identify the original physical corpus before staging. Missing binary or input means reconstruct from receipts or record the precise missing artifact. |
| First action on G01 | Run the read-only receipt comparison below. Freeze a plan before any GPU work. Use [COORDINATION.md](../COORDINATION.md) for admission, shutdown and verification. |

To resume after compaction, read applicable instructions, this section and the
active contract. Record real branch, HEAD, diff, tests, process identity,
reservations and completed effects before deciding whether to reuse or repeat
work. Update the table after each significant result and before handoff.
A paused goal uses `/goal resume` once the blocker clears. A new thread uses
the command for the same incomplete milestone. Independent review checks
actual dispatch, raw receipts, mismatched workloads, omitted negatives and
pending effects against its contract. A real blocker requires the minimum
missing information or resource and the exact recovery action. It never
supplies acceptance evidence.

## Canonical mapping and sequence

| Goal | Priority | Original ECO | Specialist ownership and additions |
| --- | --- | ---: | --- |
| [G01](ECO-MILESTONES.md#g01--p0--performance-recovery-scheduler-and-documentation) | P0 | 7 | [Spark SP01–SP18](../DGX-SPARK.md), [Strix benchmark archive](../benchmarks/models/qwen3.8-flash-next/README.md), [reactive inference](../INFERENCE-REACTIVE.md). Adds exclusive cold scheduling and Point qualification children. |
| [G02](ECO-MILESTONES.md#g02--p1--codex-as-a-local-primary-agent) | P1 | 3 | [HTTP](../reference/HTTP.md) and [Responses](../reference/OPENAI-REACTIVE.md). Adds local Codex end-to-end integration. |
| [G03](ECO-MILESTONES.md#g03--p1--primary-agents-delegations-and-exclusive-benchmarks) | P1 | 0 | POOL-A through POOL-F. [Discovery](../reference/agent/DISCOVERY.md), [coordination](../COORDINATION.md) and LA14/LA16 where they apply. |
| [G04](ECO-MILESTONES.md#g04--p1--batching-exact-reuse-and-observability) | P1 | 5 | [Reactive inference](../INFERENCE-REACTIVE.md), [state](../reference/STATE.md) and [metrics](../reference/METRICS.md). |
| [G05](ECO-MILESTONES.md#g05--p1--original-memory-restart-and-compaction) | P1 | 7 | [Agent plan](SYNAPSE-LIE-AGENT-PLAN.md#fasi-di-implementazione), LA15 for checkpoint/branch work within LA14–LA16, [context](../reference/agent/CONTEXT.md) and [durable agent state](../reference/agent/STATE.md). |
| [G06](ECO-MILESTONES.md#g06--p1--qwen4-reference) | P1 | 1 | [Backend plan](../BACKEND.md) and [model build/usage](../guides/USAGE.md). |
| [G07](ECO-MILESTONES.md#g07--p2--qwen4-q2-and-reproducible-manifests) | P2 | 2 | [Model conversion records](../../data/model-recipes/README.md). G06 establishes the reference. |
| [G08](ECO-MILESTONES.md#g08--p2--summaries-retrieval-and-continuity) | P2 | 5 | [Context](../reference/agent/CONTEXT.md), [journal](../reference/agent/EVENTS.md) and [Responses](../reference/OPENAI-REACTIVE.md). Extends G05. |
| [G09](ECO-MILESTONES.md#g09--p2--amd-npu-helper-services) | P2 | 6 | [Backend plan](../BACKEND.md), [resource ABI](../reference/ABI.md) and [coordination](../COORDINATION.md). |
| [G10](ECO-MILESTONES.md#g10--p2--layered-cache-and-concurrent-workload) | P2 | 8 | [Cache policy](../CACHE-POLICY.md), [state](../reference/STATE.md) and [metrics](../reference/METRICS.md). Builds on G04/G05. |
| [G11](ECO-MILESTONES.md#g11--p2--model-lifecycle-provenance-and-loom-kernel) | P2 | 3 | [Backend lifecycle](../BACKEND.md), [ABI](../reference/ABI.md) and [weights](../WEIGHTS.md). |
| [G12](ECO-MILESTONES.md#g12--p3--advanced-state-and-cooperative-prefill-research) | P3 | 3 | [State](../reference/STATE.md), [cache](../CACHE-STORAGE.md) and qualifying component dependencies from G04/G05/G09/G10. |
| [G13](ECO-MILESTONES.md#g13--p3--optional-modelmediaruntime-capabilities) | P3 | 7 | [Vision](VISION.md), [steering](STEERING.md), LA16 where applicable and model lifecycle prerequisites. |
| [G14](ECO-MILESTONES.md#g14--p3--two-spark-inference-distribution) | P3 | 3 | [Spark plan](../DGX-SPARK.md) and [coordination](../COORDINATION.md). Distinct from G03 job routing. |
| **Total** | | **60** | 7 P0, 16 P1, 24 P2, 13 P3. |

The later additions are `ECO-SCHED-02-P0` (parent `ECO-SCHED-02`, G01.C),
`ECO-P0-03-POINT` (parent `ECO-P0-03`, G01.D), `CODEX-LOCAL` (G02,
ECO-API-01/02/03), POOL-A through POOL-F (G03) and the Git Flow decision
below. They leave the source count unchanged. SP01–SP18 retain their
existing checklist, evidence and constraints. LA14 is mDNS watch/discovery,
LA15 checkpoint/journal branches, and LA16 later ecosystem extensions.
Their existing status and dependency rules remain in the agent plan.

## Common decisions and operating limits

- Recover already measured paths before new capability work. An explicitly
  scoped P0 scheduler child and demonstrated recovery dependencies may
  proceed within G01. A new-model result does not qualify an older path.
- Keep C17 ownership of core, libuv network, demand/backpressure, resources,
  cache and observability. Retain HIP/C++ and CUDA at their numerical
  boundaries. GPU forward remains authoritative. Source presence, build,
  selected dispatch, numerical correctness, task quality and real-model
  throughput each need appropriate evidence.
- Evaluate donors by component. Verify revision, applicable license,
  notices and local changes before adopting code. Distinguish the adapter's
  actual Gufo pin from upstream and forks. Documentation-only references
  support behavior research. Preserve other agents' work and read-only
  model/source inputs. Keep product docs independent per workspace policy.
- Record commands, exit codes, hardware/build/model identity, raw data,
  variability, failed attempts, effect state and independent validation
  where risk warrants. Use focused fixtures or BDD for critical transitions.
  Use CTest and sanitizers for lifecycle/parser/metrics changes. Use separate
  controls for timing, quality, diagnostics and resource teardown.
- Work a single active milestone to its verified exit or a concrete
  blocker. Finish independent work when a dependency is missing. Do not
  repeat failed operations unchanged. A research milestone may conclude with
  evidenced deferral or rejection, while implementation acceptance requires
  demonstrated behavior. Report actual resource state at each handoff.

| Owner node alias | Authorized planning use | Future pool |
| --- | --- | --- |
| `spark156` | Frozen reference CUDA deployment. Read or reuse the authorized service only when applicable. | Primary/worker only while compatible with the frozen service. |
| `halo157` | Strix Halo gfx1151 Ryzen AI MAX+ 395 / Radeon 8060S / 128 GB. Coordinate HIP or future NPU admission. | Primary or worker after checking actual capacity. |
| `spark158` | CUDA development/qualification under the Spark plan. | Primary or worker. |
| Strix Point | Historical gfx1150 qualification. Confirm availability and ownership at execution time. | Outside the three-node pool. |

Discover active endpoints, models, occupancy and leases through existing
coordination channels. Private addresses and credentials belong in operator
configuration. Never infer GPU admission from an inventory entry or a quiet
device. Follow the [coordination protocol](../COORDINATION.md) for heavy model
hashes, conversion, GPU runs and remote builds, and verify teardown under that
protocol. The frozen Spark deployment remains excluded from changes without
a specific owner instruction.

## Evidence and open conflicts

| Requirement(s) | Retained evidence and scope | Open issue and next action |
| --- | --- | --- |
| ECO-P0-01/02/03/05 | November 29 and December 5 C1 walks share physical input `c52664c9…19e`, core walk geometry, 128 frontiers, PP2048/TG128, cache policy and reported YaRN2/allocation. At 2K Q2 AR is 1572.61/27.93 → 1391.54/30.31 PP/TG, an observed PP −11.51%. December's 256K Q2 AR is 1035.80/29.79. December Q2/Q4 AR/MTP match 16,384 tokens within each model, but across dates Q2 matches 53/128 frontiers and Q4 44/128. | One walk per reported mode provides no repeated 2K spread. Verify timers, runtime, dispatch and precise binary provenance. Repeat before attributing a causal regression. Keep cross-date token drift visible. [November 29](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-11-29/README.md), [December 5](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md). |
| ECO-P0-01/02 | November 28 separate short same-phase selection measured Q2 AR 1753.015 PP/27.932 TG, Q4 AR 1598.163/26.253. November 29 Q4 AR C1 short allocation, 8K concurrent protocol, reached 1761.48 PP, distinct from the original-layout 256K C1 walk. December's 2K Q4 AR and MTP are 881.06 and 456.01 PP. December 256K Q4 AR is 727.35/28.17. December C8 used original Q2 and lossless packed Q4 backing with separate timing. | Owner ~1700/~1800 PP leads have short or different-protocol evidence but lack a verified matched release pair for those exact peaks. Investigate the 2K Q4 MTP outlier separately. Reproduce each layout, allocation and mode with matching conditions and retained raw identities. [November 28 receipt](validation/qwen-mtp-target-prefill-2026-11-28.json), [release comparisons](../PROGRESS.md). |
| ECO-P0-04 | Spark r7 `328d2fe3` / reference `89eb38d9` uses MLX affine4/group32, C/CUDA, SSD PLE, KV8, C1, no MTP, chunk2048 and TG256. At 8K, 64K and 128K it reports PP/TG 2597.14/32.22, 2384.32/30.65 and 2159.28/30.38. The 64K row may explain the ~2400 owner recollection. | r7 PP includes first sampling. Antirez/FP8 paths differ in format/timer. SP16–SP18 are still checked open in the baseline. Preserve accepted functional slices and verify the corresponding fixed-2K path before claiming recovery. Required binary/build provenance and live availability remain open. [Spark plan](../DGX-SPARK.md). |
| ECO-SCHED-02-P0 | Current FAIR defaults to decode-first under the reactive turn. SWEEP revisits slots and decodes at the end of the turn. The retained November 29 C2 phase trace shows no overlapping intervals and does show decode between prefill chunks. | Per-kernel exclusion falls short of full cold-prompt exclusivity. The owner's separate synthetic FAIR/SWEEP traces need in-tree reproduction. Keep old policy controls, verify real KV exemption and prove the server dispatch contract in a separate change. [Owner scheduler](../../src/core_owner_schedule.c), [previous phase proof](../PROGRESS.md#november-29--qwen-prefill-and-decode-separation-at-c2). |
| ECO-P0-03-POINT | Point HX 370/890M ROCm 10 with original Unsloth UD-Q4_K_XL, PP2048/TG128, historically 479.881 PP/10.440 TG C1 (three samples) and 32.837 aggregate TG at C8. | This is proof for that build/weights/workload. Verify live eligibility and repeat a brief same-platform gate after shared changes. [Point report](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md). |
| ECO-P0-06 / ECO-API-01 / CODEX-LOCAL | Actual base HTTP docs describe C17 Chat/Responses, retained behavior and SSD-related state, and cite existing Pi evidence. Pages source has release/report updates at `92ff15b8f`. | Historical blanket absence wording cannot describe the current surface. Audit remaining docs/Pages drift and confirm deployed revision separately. No end-to-end native local Codex proof from the intake's read-only investigation. [HTTP contract](../reference/HTTP.md), [Responses evidence](../reference/OPENAI-REACTIVE.md). |
| ECO-MEM-01/03/08/09 | Existing journal, artifacts and guarded compaction persist. Exact agent count remains null in the current context contract. `feature/agent-checkpoint-frontiers@a0a60fa08c9aaa304a08241178702a8e4fa4de18` and `feature/agent-control-checkpoint-composition@56456adbd5272d7b9f38d195021ca2367ede3c4e` retain related work. | Inspect branch ancestry, receipts and accepted scopes before redoing LA15 work. Verify original-turn retrieval, real-model retention and unresolved effects separately. [Agent plan](SYNAPSE-LIE-AGENT-PLAN.md), [agent alpha](../guides/LIE-AGENT-ALPHA1.md), [context contract](../reference/agent/CONTEXT.md). |
| ECO-EXT-03 | December Strix release retains two-image Q2/Q4 AR/MTP evidence with separate Q8_0 projector. | This qualifies its listed vision cases, with wider media support and persistence still open. [Vision receipt](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/vision.json). |

### Revision evidence and preservation

The repository is non-shallow. Read-only `git ls-remote origin` confirmed
`master` at `34b186381e27c945fa8db5e2522749593139c013`, `develop` at
`9e793a64d725394ee5763b03dd1f143a4a2d8a6c` and `gh-pages` at
`92ff15b8f7eb3f4b2990aac0dbe72783c0caede7`. Cached tracking refs for master
and Pages lagged those tips. By local ancestry, the release commit is the
second parent of local `develop` at `cec2086cb` (master…develop 0/1).
The remote develop anchor is 3,726 commits behind local develop. The
cross-platform feature has two additional commits over local develop
(`9115f7971`, `8a64f5f38)) plus a separate working diff. That is a CUDA
Q4 candidate, not an accepted overall performance baseline. Select candidate
revisions by actual ancestry and retained qualification, not branch names.
P00 leaves specialist histories and the release/Pages tips intact.

### First P0 comparison

Use the first **physical 2,048-token frontier, Qwen3.8 Flash Next original
Antirez Q2, C1 AR, chunk 2,048, TG128, serving KV off**. The first point
avoids restore/replay. Match capacity (262,273) and YaRN2 to the historical
release arms, or record a controlled matched adaptation separately. Repeat
saved/rebuilt November 29, published December 5 and actual candidate under
the same documented controls. Predeclare repetitions, warmup treatment and
tolerances from repeated controls. Keep the two original raw rows visible.
Start by checking the retained corpus/binary identities and inspecting the
existing JSONL contract before selecting an exact runtime command.

From the repository root, the initial receipt inspection is reproducible
without a model, host access or GPU:

```sh
git worktree list
git log -1 --format='%H %s'
base=docs/benchmarks/models/qwen3.8-flash-next/strix-halo
python3 - "$base" <<'PY'
import csv
import json
from pathlib import Path
import sys

base = Path(sys.argv[1])
reports = (
    ("2026-11-29", "receipts.json", ("walk", "binary"), ("walk", "input")),
    ("2026-12-05", "qualification.json",
     ("models", "q2", "build_sha256"), ("models", "q2", "physical_input_sha256")),
)
def get_path(document, path):
    for component in path:
        document = document[component]
    return document

for date, receipt_name, binary_path, input_path in reports:
    folder = base / f"release-{date}"
    receipt = json.loads((folder / receipt_name).read_text())
    with (folder / "corpus-walk-256k.csv").open(newline="") as stream:
        samples = [row for row in csv.DictReader(stream)
                   if (row["model"], row["mode"], row["prompt_tokens"])
                   == ("q2", "ar", "2048")]
    assert len(samples) == 1, (date, len(samples))
    row = samples[0]
    print(date, get_path(receipt, binary_path), get_path(receipt, input_path),
          f"PP={float(row['prefill_tps']):.2f}", f"TG={float(row['decode_tps']):.2f}")
PY
```

[Core bench invocation and timer definitions](../guides/BENCHMARKS.md#shared-core-corpus-walk).
The retained CSV lists the sample and original timers where available. Recover
the original run manifest to select the exact CLI flags and environment. If the
binary, original tensor identity, input or timer cannot be recovered, record
that blocker and do the independent source/dispatch audit. A frozen matched
plan precedes any staging.

## Decision record · Keep Git Flow during stabilization

**Accepted December 10, 2026.** Continue feature branches from develop.
Keep release/hotfix lanes and their backmerges as defined by workspace rules
(`master` is this repository's release branch). Keep site changes isolated
from the engine, and keep source comparisons in separate worktrees. One
owner per area checks the diff and evidence before integration. Keep traceable
base, reviewed source, tested build, raw results and backmerge destinations.
Integrate/release/publish only with applicable authorization.

After stabilization, evaluate a simpler parallel-agent workflow with observed
conflict/rework counts, integration and branch age, failed/duplicate merges,
and ability to reproduce a tested release. Include shared-resource
coordination and rollback cost. Record a separate decision before changing
branch policy. P00 records the existing workflow.

## Coverage verification

Run the following command at the worktree root. The independent index of
prefix/ordinal ranges comes from the source appendix. The explicit membership
in each goal contract gives a second check on row IDs. The check rejects
duplicate or missing rows, unreferenced catalog sources, unknown
dependencies and dependency cycles. It also checks the fixed specialist
identifiers and separately accounted additions.

```sh
python3 - <<'PY'
from collections import Counter
from pathlib import Path
import re

docs = Path("docs/development")
catalog = (docs / "ECO-REQUIREMENTS.md").read_text()
sources = (docs / "ECO-SOURCES.md").read_text()
contracts = (docs / "ECO-MILESTONES.md").read_text()
roadmap = (docs / "ROADMAP.md").read_text()
widths = {"P0": 7, "API": 6, "SCHED": 4, "CACHE": 8, "OBS": 3,
          "MEM": 10, "MODEL": 7, "NPU": 7, "EXT": 5, "DIST": 3}
expected = {f"ECO-{family}-{number:02}" for family, width in widths.items()
            for number in range(1, width + 1)}
rows = [line.strip().strip("|").split("|") for line in catalog.splitlines()
        if line.startswith("| ECO-")]
identifiers = [row[0].strip() for row in rows]
assert len(expected) == 60 and Counter(identifiers) == Counter(expected)
assert Counter(row[1].split()[0] for row in rows) == {
    "P0": 7, "P1": 16, "P2": 24, "P3": 13
}
assert all(len(row) == 7 and all(field.strip() for field in row) for row in rows)
source_ids = re.findall(r"^\| ([A-Z][A-Z0-9-]+) \| \[", sources, re.M)
cited = {source.strip() for row in rows for source in row[6].split(",")}
assert len(source_ids) == len(set(source_ids)) == 58
assert cited == set(source_ids), (cited - set(source_ids), set(source_ids) - cited)

dependencies = {row[0].strip(): {dep.strip() for dep in row[5].split(",")}
                - {"—", "LA15"} for row in rows}
assert all(deps <= expected for deps in dependencies.values())
unresolved = set(identifiers)
while unresolved:
    ready = {item for item in unresolved if not dependencies[item] & unresolved}
    assert ready, f"dependency cycle: {sorted(unresolved)}"
    unresolved -= ready

sections = re.split(r"^## (G\d\d) · .*\n", contracts, flags=re.M)
goals = dict(zip(sections[1::2], sections[2::2], strict=True))
assert list(goals) == [f"G{i:02}" for i in range(1, 15)]
members = []
for goal, size in zip(goals, [7, 3, 0, 5, 7, 1, 2, 5, 6, 8, 3, 3, 7, 3],
                      strict=True):
    section = goals[goal]
    scope = re.search(r"^\*\*Requirements:\*\* (.+?)(?:\.|$)", section, re.M)[1]
    ids = re.findall(r"ECO-[A-Z0-9]+-\d\d", scope)
    assert len(ids) == size and f"> /goal {goal} " in section, goal
    assert f"| [{goal}]" in roadmap, goal
    members.extend(ids)
assert Counter(members) == Counter(expected)
assert set(re.findall(r"^\| (POOL-[A-F]) \|", contracts, re.M)) == {
    f"POOL-{letter}" for letter in "ABCDEF"
}
for child, goal in (("ECO-SCHED-02-P0", "G01"), ("ECO-P0-03-POINT", "G01"),
                    ("CODEX-LOCAL", "G02")):
    assert child in goals[goal] and child in roadmap, child
assert "Decision record · Keep Git Flow" in roadmap
for filename, family, ordinals in (("docs/DGX-SPARK.md", "SP", range(1, 19)),
                                    (str(docs / "SYNAPSE-LIE-AGENT-PLAN.md"),
                                     "LA", range(14, 17))):
    document = Path(filename).read_text()
    actual = set(re.findall(rf"^\| ({family}\d\d)\b", document, re.M))
    assert {f"{family}{i:02}" for i in ordinals} <= actual
print("60/60 ECO, 58/58 linked sources, 14/14 goals, 6/6 POOL children, SP/LA preserved")
PY
```
