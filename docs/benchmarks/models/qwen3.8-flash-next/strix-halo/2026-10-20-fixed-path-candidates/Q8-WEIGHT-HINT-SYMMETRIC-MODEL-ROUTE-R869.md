<!-- SPDX-License-Identifier: MIT -->
# Q8 weight-load hint: symmetric model-route qualification R869

**Completed and retired.** Both original-model profiles, independent review,
55 collected artifact hashes, saved CPU trace replay and two external retirement
scans pass. Admission16:09:04.866728UTC, keeper1327787/start146889872;
release16:09:45.161001UTC on2026-11-07. Strong closure SHA256
`20fa9360ba1accdc8df5735da52259ad71ec463f531ed3f188db3d416ed8cc5b`;
release SHA256
`3f5fb411a6a14a65340cf088276471abae808d337b5706630501d86653af5868`.

| Observed quantity | Control OFF | Candidate ON |
| --- | ---: | ---: |
| Target GPU dispatches | 192 native | 192 hint |
| M16384 / M13312 | 144 /48 | 144 /48 |
| Host submissions | 96 native | 96 hint |
| Failed host submissions | 0 | 0 |
| Target GPU calls before /after first graph launch | 48 /144 | 48 /144 |
| Capture begin /end /instantiate /replay API calls | 2 /2 /2 /6 | 2 /2 /2 /6 |

Both expected full code objects match the actual loaded images, with native
prefill fallback and all other dispatch counts/geometry unchanged. Four output
IDs match as a diagnostic, not a quality gate. No exact graph-node membership
or unprofiled throughput improvement follows from this diagnostic. Local
post-release replay peak57.5C; evidence transport peak53.75C. The actual
symmetric link is now route-qualified for the matched canonical comparison.

The actual R868 captured client preserves the C17 owner in both arms and wraps
the numerical leaf. Its SHA256 is
`b7c5d1172bb1830eb9dc10f68ccebf022b4c07c73b834fcd542f52b4f0efb70a`.
The original R864 route witness used the earlier asymmetric host seam and does
not qualify this new link. No throughput improvement is claimed here.

Frozen plan SHA256:
`e8bf98c6b7da38b9768850e4091b2f4c26aa7ef01c8172a42d2cb322ec63b661`.
The scope is two original-Q2 C1 AR diagnostic profiles over identical physical
8192-token input, chunk2048, TG4, cache0, Yarn2 and the same binary. Only the
private weight-hint selector changes. Kernel and HIP API traces must confirm
192 native versus 192 hint dispatches, the same reached shapes and all other
kernel counts/geometry, full loaded-module identity and eager/capture/replay
observations. Exact graph-node membership is not claimed by these API traces.
Host submission counts and GPU replay counts are separate quantities.

CPU-only method checks pass 76 refusal cases, preserve failing child exit7,
and verify the unchanged owned runner main/control flow. Artificial API/image
fixtures qualify only the reader. Local peak64.25C. The actual R868 binding
rechecks all874 artifacts,31 actual CTests,10 C17 and2 host-only HIP units.
The case and review sources remain byte-identical to R864.

Fresh read-only lookup passes: predecessor is R868 release
`b9cf4f601298e7b18d503c99b5ba59c26b263cd5ea108a51bb44ad78dbdf9e06`,
boot/registry/KFD/model metadata/SDK/resources/cache inventory agree. CPU42.25C,
GPU37C at lookup. This lookup is not admission. The standing owner-waived FD
and port policy is explicit; live gates, owned groups, bounded commands,
independent review, strong closure, release and external scans remain required.
Two commands are bounded900s each, whole scope2400s, remote CPU100C.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r869-q8-weight-hint-symmetric-model-route/`.
The frozen preparation below is retained as the original protocol record.
No new numerical kernel, model mutation, build, install, tuning, cleanup,
default change or future grant.
After actual route qualification, the next comparison is unprofiled matched
PP2048/TG128/C1/cache0, two process warmups and ABBA through256K.
