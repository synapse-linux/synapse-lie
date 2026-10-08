<!-- SPDX-License-Identifier: MIT -->
# Tokenizers output-decoder reference

These independently fetched official Hugging Face Tokenizers source files are
reference text at v0.23.1 commit
`7f1623b90b5adfb9bc327d4c3468d2f70bbce262`. `git ls-remote` recorded the tag;
the annotated-tag dereference was empty. Original Rust files and
[Apache-2.0 license](reference/LICENSE) are unchanged. No Rust code is compiled
or invoked, and no dependency is installed.

| Local reference | Upstream path |
| --- | --- |
| `reference/byte_level.rs` | `tokenizers/src/pre_tokenizers/byte_level.rs` |
| `reference/tokenizer_mod.rs` | `tokenizers/src/tokenizer/mod.rs` |
| `reference/LICENSE` | `LICENSE` |

`src/tokenizer_decode_bytelevel.c` translates the bytes-to-Unicode inverse
and ByteLevel whole-token fallback; its SPDX is MIT AND Apache-2.0. C17
metadata ownership and joined UTF8 decoding are first-party MIT. The selected
decode API retains added-ID precedence, omitted unknown IDs and
`skip_special_tokens=false` behavior. These files are a decoder reference,
not a complete tokenizer import or current model/SDK qualification.

Each decode retains the original per-token conversion and complete joined raw
vector, without a construction-time byte cache. The separate shared C17
stream/stop consumer translates TensorFold v0.6.1 reply rules and retains its
Apache-2.0 LICENSE/NOTICE under `third_party/tensorfold-v061-path`.

[Current source-only scope](../../docs/TOKENIZER-DECODE-SOURCE.md).
[Shared stream/stop scope](../../docs/TOKENIZER-STREAM-SOURCE.md).
[Frozen textual identities](../tokenizers-decoder-source-audit.json).
