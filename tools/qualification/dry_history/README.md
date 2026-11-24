<!-- SPDX-License-Identifier: MIT -->
# Saved-output DRY history diagnostic

This C17 tool reads a tokenizer metadata catalog and saved physical output IDs.
It runs the owned tokenizer, UTF-8/reasoning decoder and DRY implementation on
the CPU. It does not load tensor payloads, run a neural forward pass, draw RNG,
modify a task or change a production sampler.

The two fixed configurations use multiplier 1, base 1.75, allowed length 2 and
a 64-token history. Both retain newline, colon and asterisk breakers; the control
also retains the quote breaker. For each chosen token the private output records
its two logit penalties, a generic quote-token penalty probe and channel byte
intervals. Token IDs and decoded content are not printed to standard output.
Answer and thought reconstructions are written to private files for comparison
with the canonical decoder. Outputs are exclusive-created with mode 0600.

Build with CMake from this directory. `LIE_TEST_SANITIZERS=ON` enables ASan and
UBSan for the tool and its complete C17 dependencies. An explicitly supplied
`LIE_DRY_HISTORY_TEST_DRIVER` can register an input-bound CTest; no model test
or fixture is discovered automatically.

```
lie-dry-history CATALOG LOGICAL_MODEL_BYTES OUTPUT_IDS_JSON PRIVATE_OUTPUT_PREFIX
```

Inputs must be regular files. The catalog is bounded by the GGUF header limit;
the ID array is bounded by 16 MiB and 1,048,576 in-range integer entries. The
catalog is parsed with its original logical model size but no model payload is
read. The channel format is the pinned Qwen format with reasoning initially open.

The first 64 output positions have unknown prompt history and must be excluded
from exact-history claims. Later windows reconstruct the unfiltered accepted
physical IDs; a caller must verify that history contract for its source. A
changed penalty is not evidence of changed selection: neural logits, alternative
probabilities, RNG state and a counterfactual generated trajectory are absent.
