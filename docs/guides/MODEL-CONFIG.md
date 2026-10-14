<!-- SPDX-License-Identifier: MIT -->
# Explicit model profiles

The HTTP server and `synapse-lie-bench --suite core` use the same C17 profile
loader. A profile is loaded only with `--config-dir DIR`; the normal server
startup without `--model` remains management-only. The default corpus-walk and
other legacy benchmark suites do not yet consume these profiles.

`DIR/config.yaml` selects a file in `DIR/profiles/`:

```yaml
version: 1
profiles:
  directory: profiles
  default: example
```

`DIR/profiles/example.yaml` can define the shared core settings:

```yaml
version: 1
id: example
model:
  path: model.gguf
  context: 8192
prefill:
  chunk_tokens: 2048
  capacity_tokens: 4096
serving:
  max_active: 1
generation:
  max_output_tokens: 128
```

The model path is resolved relative to the configuration directory, then from
configured role-specific roots. Recursive basename search is bounded and
rejects ambiguous matches. `--profile NAME` selects a different file and
requires `--config-dir`. Explicit command-line values override the profile;
the same rule applies to model/MTP/vision paths. The configuration object owns
its resolved strings until process exit.

Use `--config-check` with `--config-dir` to print the normalized core options
without opening the model or using the GPU. This check still verifies that
profile-owned artifact paths refer to regular files. The server and core bench
print the same fields, including paths, context, chunk, active jobs, cache,
prefill capacity and generation policy. For a core benchmark, `--tg` overrides
the profile's output-token default; on the server use `--max-output-tokens`.
For physical input IDs, the bench remains a raw-token client; HTTP chat adds
its own template and wire semantics.

Profile loading and a successful check establish configuration parity only.
Original-weight correctness, model-family capability and performance still
require their separate qualification and GPU coordination gates.
