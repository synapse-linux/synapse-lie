<!-- SPDX-License-Identifier: MIT -->

# Q2 panel code-load ownership: source intake, 29 October 2026

This is an address and register-label analysis, with no new GPU kernel, model
run, performance measurement or causal timing conclusion. Normal selection and
the immutable running R570 comparison remain unchanged. It belongs to the
existing P03 single-layout compatibility work.

The saved R565 scalar panel reader is correct but 3.485216% slower than its
matched native operator. Changing its row coordinates reduced static address
instructions without removing that regression. The retained source/ISA records
are rehashed here, including all three complete device images. All three have
the same 17 global b32 loads and 16 global u8 loads in the selected function;
the original arithmetic is unchanged. Native and row-coordinate instances use
473/515 instruction packets and 78/83 VGPR, respectively. These are static
counts, not executed instruction totals or measured occupancy.

The original Rows4 wave has two independent 16-lane superblock groups. It reads
four output rows, with the original three physical Q2 blocks per row. Physical
K768, logical K640 and the original padding are retained. Each lane's code word
is spread across four separated panel planes. This changes address locality
even though no code, affine scale, half2 bit or source byte is removed.

The host address oracle reuses the qualified panel map. Across all 640 four-row
tiles and experts 0/511 it checks the unchanged expert extent and every code-word
destination. Three wrong register-transpose networks and four invalid address
calls reject. This is host address arithmetic, not a CPU model forward or a new
floating-point numerical qualification.

The following table counts aligned-region intersections separately for each
source weight-load group, then averages across the 640 tiles. The three region
sizes are sensitivity parameters; none is asserted to be a hardware transaction
size. Repeated intersections can hit cache, so these are not DRAM counters.

| Symbolic region bytes | Native groups | Current panel groups | Proposed code-owner groups |
| --- | ---: | ---: | ---: |
| 32 | 105.5 | 108 | 84 |
| 64 | 86.75 | 108 | 72 |
| 128 | 69.5 | 108 | 72 |

All three mappings request 2304 weight bytes including repeated lane reads and
touch 1008 distinct original bytes per complete four-row wave. The proposed
ownership retains the current panel's whole-wave address union: 33/18/18 regions
at 32/64/128 bytes, versus native 32/16.5/8.75 on average. It therefore does not
remove the panel's wider whole-wave footprint at the larger symbolic sizes.

The distinct proposed axis loads one code plane across all four rows before
restoring each original lane's word. A two-stage register transpose preserves
all 122880 code-word owners exactly. In ASCII:

```text
load_owner_row = (lane % 16) / 4
load_owner_word = lane % 4

for plane = 0..3:
    code[plane] = original_panel_word(row0 + load_owner_row,
                                     superblock,
                                     plane * 4 + load_owner_word)

transpose the two row-index bits with the two register-index bits

for output_row = 0..3:
    code[output_row] is now the original word for this lane and output_row
```

The modeled scalar network adds four lane shuffles and twelve register
selections per active lane/K iteration. There is no compiled candidate yet:
register allocation, temporaries, scheduling and actual instruction lowering
are unmeasured. Cache reuse, these added operations and longer fragment
lifetimes can erase the apparent address-group advantage. Scales, half2 values,
Q8 inputs and original dot/FMA/reduction order would remain unchanged.

After the current R570 decision, compare this distinct ownership mechanism with
the current dominant-family priorities before implementing or admitting it.
Any useful candidate still needs complete encoded-output/FP64/graph/image and
matched operator gates. R563/R565 are not rerun unchanged. A scalar success
alone would not adapt the other source callers or remove the model's
15854469120-byte duplicate mirror; typed layout and source/graph lifetime work
remain. No MTP resumption or future GPU window is implied.

[Reproducible source-only record](../../../../../../evidence/q2-ar-prefill-recovery-20261019/q2-panel-code-owner-intake/result.json).
