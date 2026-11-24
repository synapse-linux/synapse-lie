<!-- SPDX-License-Identifier: MIT -->
# R708: private Q8 tiled-weight preparation

This checkpoint implements and CPU/static-tests lossless eight-block weight
tiles. Its later [actual GPU gate R709](Q8-WEIGHT-TILE-COMPONENT-R709.md) passes
numerics but regresses on both shapes. No model caller/default is connected;
this preparation itself is not a GPU timing or model PP/TG result.

One selected numerical body remains authoritative. A reversible three-anchor
composer changes only weight-address/code/scale loads into a build-local include.
Input loads, original rounded products, ordered FMAs, wave reduction,64-thread
geometry,2560B LDS and one barrier retain their source contract. The canonical
body is not edited or copied persistently.272-byte tiles contain16 original
scale bytes then256 original signed-code bytes, with no requantization, precision
change or model mutation; partial-tile unused bytes retain their poison.

The C17 borrowed-loan policy supports the two reached ordinary-AR non-MTP
K2560/M16384-or13312 shapes. It validates descriptor fields, budget, integer
overflow, spans, alignment and disjointness before enqueue. No allocation,
ownership, CPU forward or stream synchronization occurs in these entries.
Callers must order packing, retain the mirror through graphs and retire users.
No normal model caller uses this private entry.

Five actual CTests pass: reversible composition plus normal and ASan/UBSan/
LeakSanitizer layout and exact-entry checks. An independent inverse maps2255186
bytes across eight partial/full cases and all65536 scale patterns; guards and
poison remain. Each entry-test mode rejects98 invalid bindings, accepts both
shapes, preserves the stream and injected HIP error, and tests non-MTP gating.
Ten missing/ambiguous/repeated composition defects are rejected.

Real C17/C++20/HIP20 gfx1151 objects build. All96 selected native functions and
full metadata are byte-exact against the retained R654 vector image. The tiled
consumer has37 VGPR/13 SGPR versus native36/11; both have2560B LDS,one barrier,
zero scratch/spills and24-byte/three-pointer ABI. The packer has14/7,zero LDS/
scratch,three explicit arguments and recorded compiler-hidden entries in280B.
Static counts are not occupancy, numerical, physical-bandwidth or speed evidence.

R366 used global far code/scale planes: its M16384 small mixed-order positive
and M13312 regression remain. R605 was original-AoS buffer addressing; R106 was
prefill SSM. Their results are not silently transferred to this tiled format.
Local failed compose/auditor attempts, argv/logs and corrections remain. GPU
visibility was masked throughout preparation, CPU bound98 C. R709 records the
actual GPU numerics/timings and private-OFF decision. NormalR654,MTPpaused.
