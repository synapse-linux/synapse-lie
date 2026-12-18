<!-- SPDX-License-Identifier: MIT -->
# Q4 chat controls at 14K

The [projection crossover](../README.md) measured numerical changes
on a fixed trajectory. This test instead gives the ordinary C1 AR
decoder its own choices. It uses two native chat requests with seven
2,048-token prompt calls each, context capacity 262,273, YaRN2,
temperature zero, thinking off, no MTP, no serving cache and a limit
of 64 output tokens. The linked observer counts host submissions
during prefill. Do not compare its timing to the uninstrumented build.

- [Fixture and template](requests_14k.py) render the model's template
  independently, checking vocabulary, merges and template against
  the earlier Q2/Q4 identity. Check the digest of every physical input.
  The case owner corrects GREEN-18 to VIOLET-42 in the middle of a log.
  Separately the depot starts with 17 boxes of 23 washers and removes
  29 individual washers in a later entry.
- [Device-run audit](natural_review.py) checks job identity, dispatch,
  physical tokens, stop reason and output bounds. Both profiles use
  the same first four chunks. For the last three, only the extended
  profile submits wide down. GDN panel and HC deferral stay off for
  both late profiles. Order is base/extended then extended/base.
- [Result replay](natural_result.py) checks custody, binary identity,
  native chat rendering and the pre-existing independent task grader.
  A stop is necessary. For recall, allow only the corrected label with
  surrounding whitespace. For arithmetic require an object with a
  single integer field `remaining` equal to 362, rejecting duplicate
  keys. Token equality is recorded separately from correctness.

In the retained unified checkout run
`bash evidence/g01-q4-natural-14k-20261217-r1/restart.sh`.
This requires the local reference inputs, NumPy, Jinja2 and the
sealed parent records. It reads the previous projection evidence
and runs offline checks only. The December 17 combined profile is
diagnostic. These tasks do not cover tools, sampling, concurrency,
MTP, context lengths beyond 14K or general chat quality.

## Results on December 17

Both paths passed the two tasks. Recall emitted six IDs and stopped.
Arithmetic emitted twelve IDs and stopped. The ID sequences matched
within each pair. The three late chunks had zero wide-down submissions
per chunk in the control and 96 each in the extended arm. Both had
zero late panel and HC submissions. This agreement coexists with the
different seventh choice on the earlier forced history. Neither test
defines an automatic promotion rule by itself.
