<!-- SPDX-License-Identifier: MIT -->
# Expanded IQ2 codec foundation

Distinct `LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED` tiles retain the complete4224-byte
SP02 source prefix and add8192 bytes of decoded signed-magnitude nibbles.
Magnitude selectors0/1/2 represent exactly8/25/43; bit2 is the sign. Bit3
of the first four nibbles repeats the group-scale bits, avoiding a decode
read of the original ID/auxiliary plane. Original F16 scale bits and group scale fields are untouched. This is an in-memory
lossless representation, not a model conversion or Q4 requantization.

C17 pack/unpack tests under ASan/UBSan pass. They verify original byte inverse,
expanded coefficient identity, every byte field, and the Cartesian product
of256 IQ2 grid indices and128 sign patterns, including parity signs, both
matrices, row/block boundaries, invalid layouts and extent overflow.
No original model was accessed and no GPU work was run.

A CUDA four-value reader is implemented alongside DS4 `expert_value4`, using
register byte permutes for magnitude/sign expansion and the original scale
arithmetic. It is not yet built, selected or GPU-qualified. Owner allocation,
explicit layout propagation/validation, Spark prefill prefix stride, DS4
launch integration and complete-path validation remain to be done before
performance testing. Existing default and packed format are unchanged.

`memory-sizing.json` gives a preliminary37.5GiB increase when the expanded
allocation replaces the old packed gate/up allocation. The extra bytes must
be admitted by the C17 owner; preliminary arithmetic is not admission.
