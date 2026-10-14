# Dedicated Spark benchmark thermal telemetry

The separately admitted `.156` HTTP service uses a service-only ACPI guard of
100 C at the owner's direction. All seven firmware ACPI critical trips are
104.8 C; startup requires at least 4 C between the selected guard and the
lowest trip, and each observation checks the trip has not changed. This
service checks the GPU driver's reported thermal headroom with a 5 C guard and
retains the NVMe sensor limits. The `.156` host has no active
`dgx-fan-control` service or executable, so this profile does not report fan
steps. It neither writes sensor limits nor changes cooling or GPU clocks.
The benchmark profile below and its default limits are unchanged.


The owner confirms that `.158` has an installed dynamic fan controller and
directs using its power level to monitor benchmarks, rather than a generic
85C stop. `spark-container.py` now explicitly accepts the
`fan-controller-firmware-margin-v1` profile. It performs read-only observations;
it does not change fan settings, power, clocks, firmware or kernel policy.
Historical source capsules and their conservative observations remain intact.

The installed `dgx-fan-control` curve reaches 12/12 at 70 C. That is the maximum
fan power level, not a temperature reading or an automatic benchmark failure.
The controller is active, and status reports both its level and hottest sensor.
The supervisor records those values every observation; at 12/12 it reduces its
observation interval from 1.0 to 0.5 seconds while inference continues normally.
It does not insert cooling pauses into the model's prefill/decode path.

Host-run jobs using `tools/spark-run.py` can select
`--thermal-profile fan-controller-firmware-margin-v1` to apply this same
read-only fan, ACPI and GPU firmware-margin monitor. The default remains the
conservative profile; the selected profile is recorded in the supervisor receipt.

All seven ACPI zones currently expose a firmware critical trip of 104.8 C. The
experimental supervisor uses the lower of 95 C or the lowest critical trip minus
10 C: currently 94.8 C. This is a benchmark guard with margin, not a statement of
recommended continuous operating temperature. GPU admission uses the driver's
signed `temperature.gpu.tlimit` headroom and stops at 5 C or less remaining. A
positive T.Limit is headroom; it is not the current GPU temperature. See the
[NVIDIA telemetry definition](https://docs.nvidia.com/deploy/nvidia-smi/index.html#temperature).
NVMe limits retain their separately reported max/critical values; the current
composite max is 82.85 C. GPU/ACPI/NVMe values are never conflated.

Missing/inactive fan control, invalid readings, unexpected GPU identity, changed
firmware trips or exhausted headroom fail the selected observation. Existing
lease and owned-process checks are preserved. The default profile remains
conservative for other explicitly selected jobs; fan telemetry is selected in
the dedicated original-model comparison controller.

Native `.158` Debug, Release and ASan/UBSan compositions pass all three focused
CTest cases: the C17 boundary fixture, 14 CLI refusal cases and seven fake
firmware/controller tests. The latter cover full-speed continuation, margin
failure, malformed status/GPU readings, changed/missing firmware and an inactive
controller. These are CPU fixtures, not GPU inference. The embedded CPython
fixture retains its documented process-lifetime/LeakSanitizer limitation.

The preceding 128K attempt is preserved: its supervisor exits 125 at ACPI 85.4 C,
GPU 73 C; the model process nevertheless completes 32 outputs and exits 0 during
retirement. Both exit codes remain recorded. This corrects the earlier status
report that completion had not occurred; that attempt remains rejected under
its recorded old policy and is excluded from the new comparison.

The full engine source, C boundary and benchmark request code are unchanged
between source capsules `39d6a2b094e6993b` and `a8b94a2ec7105a01`; only the
supervision/test composition changes. The new capsule contains 1135 files and
archive SHA256 `b28ec363bf8730a175783afe184e2920bf4cc61acefaac1f08a19a43f989c34c`.
The complete original 128K direct/C17 comparison completes with model and window
exit 0. Across 493 model-arm observations, 172 report maximum fan power;
inference continues. GPU/ACPI peaks are 75/87.8 C and minimum driver headroom
is 9 C. There are no recorded policy violations. The polling interval is a
target, not a guaranteed sample period: querying telemetry also takes time.

The [full measurements and thermal chart](TENSORFOLD-PATH.md#128k-complete-path-baseline)
retain startup and inference observations separately from throughput timing.
This telemetry change does not complete the native C17 engine port. Following
the owner's latest direction, the reference remains stopped between experiments
and starts only when a test requires it; successful windows no longer imply
restarting the idle service.
