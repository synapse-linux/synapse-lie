<!-- SPDX-License-Identifier: MIT -->
# Calibrating GLM hot-path counters on gfx1151

The selected original-Q2 16K profile spends 6.382 s in routed IQ2, 4.431 s
in dense Q8 and 3.943 s in sparse PV. Recent static changes to IQ2 reduced
loads, barriers or register use without improving whole-request prefill.
Before changing another Kyojin-derived schedule, the next GPU diagnostic
must first establish whether the installed counters report their known
instruction controls accurately. A later model profile can then attribute
executed instructions; instruction counts alone do not establish latency,
DRAM traffic, occupancy or a memory bottleneck.
It cannot substitute for the unprofiled `synapse-lie-bench` PP/TG comparison.

The local GPU-masked [probe](../tests/glm53_counter_probe.hip) has one
wave32 baseline and three synthetic variants, each 16,384 threads and five
exact-output dispatches. The gfx1151 [code-object audit](../config/glm53-counter-probe-codegen-20261013-r1.json)
confirms exactly 32 additional `v_add_nc_u32_e32` in the VALU variant,
32 `ds_bpermute_b32` in the LDS variant and 32 `flat_load_b32` in the
load variant. All four kernels write one output word per lane, have no
private segment or spill, and leave guards intact. The 2 MiB load input is
deliberately small: this checks whether the selected SQ counter counts the
instructions, **not** physical DRAM traffic or attainable bandwidth.

The bounded `.157` plan will run base/variant pairs under `rocprofv3` for
`SQ_INSTS_VALU`, `SQ_INSTS_LDS` and `SQ_INSTS_TEX_LOAD`. The independent
reviewer checks every output, CSV against JSON, dispatch geometry, exact
binary/source pins and actual exits. Each counter qualifies for subsequent
GLM attribution only if its five-dispatch median variant-minus-base is
within 5% of 32 instructions × 512 waves. A failed counter remains
unqualified; no inferred scaling correction will be applied. The existing
same-repository Q2 calibration qualified `SQ_WAVES_sum` but found
`FETCH_SIZE` at roughly half its known byte input, so that derived metric
remains excluded.

After calibration, one admitted profile of the saved selected GLM binary
can filter the reached IQ2, Q8 and sparse-PV bodies. Use the qualified
instruction counters and the existing kernel-duration trace to narrow the
source mechanism, then test one concrete load/compute or layout hypothesis
with the original model. In particular, do not infer a memory bottleneck solely
from the 6.382 s IQ2 duration or from static or dynamic load counts. The model profile
and the following candidate's canonical unprofiled PP/TG screen are distinct
windows and results.
The [exact target list](../config/glm53-counter-targets-20261013-r1.json) is
regenerated from both archived 16K traces by
[`glm53-counter-targets.py`](../tools/glm53-counter-targets.py). It binds the
IQ2 pair, Q2 down, reached Q8 BK4, sparse PV and decode K4096 names to the
saved binary and archive hashes; a later model counter profile must use
these reached symbols rather than a guessed kernel name.

The local source, HIP build, static audit and reviewer syntax checks do not
run the GPU or access the original model. The Q2 owner has a frozen `.157`
window; GLM retains exact non-use through its final closure. A GLM GPU plan
will be frozen only after a new, free registry predecessor is available.
