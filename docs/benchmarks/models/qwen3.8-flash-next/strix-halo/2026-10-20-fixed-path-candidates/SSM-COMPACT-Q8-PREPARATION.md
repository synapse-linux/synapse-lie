<!-- SPDX-License-Identifier: MIT -->
# SSM compact Q8 operand preparation — R358

The reached original-Q8_0 projection M16384/K2560/N2048 costs around154ms
across36calls in the retained R335short-context profile. This private candidate
changes only its internal A operand delivery. Original code bytes and half-scale
bits remain compact in LDS and the same CodesToHalves reconstructs half operands
at fragment consumption. WMMA K16 order, BM256/BN128/BK2/WM8/WN1, eight waves,
cooperative global fetch ownership, B staging and fused convolution stay native.
No model weight conversion, reduced precision or wider-K algorithm is introduced.

The compute panels need16384code+1024scale+16384input=33792bytes. The unchanged
convolution transpose needs36864bytes and therefore determines the allocation.
Simply equating compute panels with total LDS would undercount this kernel.

| Actual compiled resource | Native | Private compact candidate |
| --- | ---: | ---: |
| LDS bytes | 49152 | 36864 |
| VGPRs | 220 | 215 |
| Private segment bytes | 0 | 0 |
| Actual scratch load/store packets | 0 | 0 |
| WMMA packets | 64 | 64 |
| Full-function instruction packets | 3877 | 3975 |

These are compiler/ELF-bound ISA observations, not GPU timing, achieved occupancy
or physical bandwidth. The consumer reconstructs each row for both lane halves;
extra conversions, scale reads and compact bank layout may outweigh the LDS
saving. The complete operator remains the acceptance unit.

Three compiled array variants retained80private bytes despite a zero VGPR-spill
counter, with real scratch loads/stores visible in ISA. Static member indexing
and static block indexing alone did not remove them. Distinct scalar vector
members for the raw lookahead then produced zero private metadata AND zero
scratch packets. All earlier objects, successful compiler exits, failed audit exits1, source
and ISA remain.
Do not equate a zero spill counter with absence of private traffic.

Both ordinary and private objects reuse the actual parent C++20/O3/gfx1151
command. All23existing device function bytes, complete ABI/resource metadata
and11public host function bytes match the retained parent exactly; one private
kernel is added. The source shares the numerical body and decoder. It is not
registered in a model or production dispatch. Only a provenance comment follows
compilation; the exact compiled probe source is retained separately. Local build
peaks remain below98C with visibility masked. No GPU kernel was loaded/launched.

Next: build and rejectively validate the complete fixed-operand qualifier,
then full QKV/convolution arrays, FP64 witnesses, tails and changed-input graphs
before any GPU performance claim. Matched component and canonical model timing
remain open. R357 continues using its unchanged saved binaries/frozen inputs;
this preparation does not alter that window, its reviewer or the normal default.
No MTP, model quality, broader P01closure, speedup or future grant is supplied.

[Commands, source identities, resources and remaining gates](../../../../../development/validation/qwen-ssm-compact-q8-preparation-2026-10-25.json).
