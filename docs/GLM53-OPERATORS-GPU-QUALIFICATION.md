<!-- SPDX-License-Identifier: MIT -->
# Flash operator qualification on .155

All eight remaining prepared modes pass on2026-10-08 using the retained
candidate binaries. The whole serial sequence takes39.334653 seconds, reads
no original model weights and produces no performance result. The earlier
31-case MMQ qualification is retained without replay. Production kernels and
the frozen benchmark remain unchanged; the runner only adds the existing KDA
executable name to its permitted list.

[Frozen envelope](../config/glm53-operators-functional-155-r1-envelope.json),
[actual outputs, exits and hashes](../config/glm53-operators-functional-qualification.json).

| Mode | Tested coverage | Actual result |
|---|---|---|
| KDA prefill | Nine whole/split/warm-state geometries | Original GPU output/state/convolution bytes match. Independent maximum absolute output error7.757689228782283e-7; state1.1464684346318421e-7; convolution0. |
| DSA state |12 geometries, near-zero latent, invalid head pair and non-finite scores | Full original GPU state/output bytes match, including causal future-row exclusion, actual2048-token suffix and128K frontier. |
| DSA selector |13 frontiers, three transitions and three non-finite patterns | Original selected IDs/scores match through the prepared1M selector frontier. |
| Decode low-rank | Four actual Q8 K128 patterns | Independent low-half scales/codes and full FP64 operator dots pass; original one/four-row output bytes match. Maximum absolute error6.408896297216415e-6. |
| Decode heads | Eight actual64-head cases | Full original packed-input/output bytes match. Sampled FP64 error4.136236384510994e-6 is conditional on packed input. |
| Decode experts | Seven coupled288-bank/top8 patterns | Original packing, ordered gate/up/down outputs, clipping, invalid-ID/fault and map-refusal controls pass. Sampled conditional FP64 error2.946937456727028e-5. |
| mHC/BF16 | Eight compositions and16 projection trials | Original full GPU arrays match. |
| Direct prefill | Four geometries at nine token lengths including2048 | Original Q8 K128/F32 router arrays match; independent maximum error8.489298872760287e-7. |

These are different case units, not a combined task-quality score. Large raw
checks counters count byte/sentinel/assertion loops, not independent quality
samples. Existing tolerances, arithmetic, inputs and comparison scopes are
unchanged; no previous qualified Qwen/vector/Q2/UD control is rerun.

KDA64-head coverage stops at33 tokens; its2048-token case has one head. The
earlier MMQ real large projection/expert cases use three tokens, while its
general2048 case uses smaller matrix geometry. Neither establishes every
full-size2048 model projection. Expert tests populate eight synthetic banks;
their288-bank layout is not original-weight memory fit. The1M selector fixture
does not establish model capacity or context serving. Independent activation
packing and complete45-layer model quality/state remain separate gates.

All four peers declare exact non-use before fresh local IP/boot/filesystem,
global KFD, thermal, source/executable and original EX|NB lease checks. Each
child has its own120-second bound and independently verified release before
the next starts. Every GPU child, runner, stage closure and enclosing controller
exits0; CPU peak86°C stays below the98°C guard. The model is never opened.

Final original release is12:25:01.317929UTC, SHAff7191a766cd9bf7aa526a0277677def774bdfb4a0b263143035a5d39feffde2;
last stage strong closure is12:25:01.376443UTC. Independent enclosing closure
at12:26:40.963636UTC verifies all16 recorded identities and nine owned groups
absent, global KFDempty, original lease52/110474256 free and collected hashes.
Its SHA is6a4725924bc493c771fa464f8fed71c5aea04667655482f37b641ce715eb4d89.
All four peers receive exact final release notifications. GLM OWN ALL hosts
NONE; no live handle, lease, waiter, reservation, queued GPU intent or future
grant remains. No .157/other-host/build/service/dependency/tuning/cleanup or
foreign-resource mutation occurs. Raw preparation/runtime evidence is192453
bytes, with no new build directory or source-copy archive.

Next qualify missing full-size geometries and actual persistent mixed-phase
model state, then independent original-model quality and fit. Performance stays
on .157 after those gates and fresh admission, using the unchanged existing
synapse-lie-bench and its canonical physical2048/chunk2048/C1/greedy/Low/cacheoff/
TG128/zero-warmup/one-repeat input. No new PP/TG rate is claimed. The goal
remains incomplete.
