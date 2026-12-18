<!-- SPDX-License-Identifier: MIT -->

# Synapse LIE GitHub Pages site

This is the static site published from `gh-pages` at
<https://synapse-linux.github.io/synapse-lie/>. It uses locally bundled Apache
ECharts, with no remote fonts, build step or CDN. Relative links work under the
`/synapse-lie/` project path.

`docs.html` is the seven-section documentation entry point: Quickstart
(`manual.html`), Models (`models.html`), Agents (`agents.html` with the dedicated `lie-agent.html`,
`pi.html` and `clients.html` guides), lie-server (`server.html`),
Actuator (`actuator.html`), OpenAI API (`openai-api.html`) and lie-bench
(`bench.html`). Server and benchmark option tables live with their respective
programs. The benchmark's `--graphs` option is the normal way to export a
measurement; its `report` suite is identified as an offline re-export
utility. `reference.html` and `cli-options.html` now redirect old links to the
appropriate reference.

The December 5 release pages document the C17 shared-core CLI, model profiles,
cache defaults, OpenAI-compatible API and management listener. The attached
Strix Halo records cover both original Antirez Q2 and Q4 through 256K in AR and
embedded MTP, and the separate Q8_0 projector passes the two-PNG functional
test on both models. See [the alpha release page](release-0.1.0-alpha.html) and
[the measured corpus walks](qwen-q2-q4-release-20261205.html).

`pi.html` contains the tested Pi profile and `clients.html` describes Codex
and Claude Code protocol gaps. The model page links official Unsloth GGUF,
model-specific MTP and vision files and labels the narrower Antirez Q2 functional scope.
`actuator.html` includes response examples from a local no-model CPU HTTP
fixture and distinguishes per-request PP/TG from Actuator's aggregate counters.
A local Codex CLI 0.159.3 probe used
an isolated configuration and ephemeral loopback mock only. It confirmed
provider selection and `/v1/responses` routing, but exposed unsupported
`reasoning`, `reasoning.encrypted_content`, `prompt_cache_key` and
`client_metadata` request fields in LIE develop. No original-weight Codex or
Claude Code qualification is claimed. The Claude Code protocol boundary is
documented against Anthropic's official gateway documentation; Codex provider
syntax against official OpenAI configuration documentation.

The first-screen artwork is `assets/hero-compute-v1.webp` (2048 × 768, WebP,
SHA-256 `0004759fce289b6be41516df567b43bebbe2aa20d5ee1e716e6bc7d`). It
was generated with the built-in imagegen tool for this site: a dark silicon
compute surface with teal/lime data paths, quiet space behind the title, and
no text or logos. CSS gradients keep the overlaid copy legible.

The benchmark explorer is driven by `data/catalog.json`. It has two request
modes: one request and concurrent requests. The one-request view offers the
literary-prompt and repeated-counting campaigns through one prompt-length chart
layout; it never merges their differing measurement rules. The concurrent view
plots prompt length on the horizontal axis and lets readers choose any measured
request counts C1/C2/C4/C6/C8 as overlaid curves. Model and GPU filters stay
compact dropdowns, while series selection is a separate, scalable control.
Unavailable combinations display an explicit empty state. To add a result, put
the qualified CSV under `data/`, add its campaign and dataset entries with a
supported `format`, and document its method, quality limits and source hash
here. Current formats are:

| Format | CSV fields read | Display |
| --- | --- | --- |
| `core-flow-v1` | `tokens`, `users`, phase rates and seconds | One complete literary prompt; or serialized prefill plus native batch decode. |
| `full-prefill-v1` | `model`, `prompt_tokens`, `prefill_chunk`, `physical_ids_sha256`, measured `warmup=False` rows and phase rates/seconds | Full prompt from empty state through 128K. |

The UI leads with prefill and decode throughput in tokens per second. Measured
phase times remain only in the expanded source table as diagnostics. Both rate
axes start at zero. The counting campaign can overlay Q2 and UD-Q4: their
2K-chunk series use identical physical prompts and
conditions. Q2 4K and 8K chunks can also be shown, but changing chunk size is
a separate diagnostic. The literary-prompt and repeated-counting protocols
are never overlaid. A model/platform without a measured CSV never receives a
fabricated number.

The chart library is Apache ECharts 6.1.0, copied from the
[official release](https://github.com/apache/echarts/releases/tag/6.1.0) into
`assets/vendor/echarts-6.1.0.min.js` (SHA-256
`b66b25aeb4df84e33199dc21694014d336d222cbd9deb0e5a7c14bd6aa0d0fd0`).
Its Apache-2.0 LICENSE and NOTICE are kept beside the file. ECharts runs only
in the browser; the LIE server has no JavaScript or Python runtime dependency.

## Source and quality

Both source CSVs are copied byte-for-byte from
`feature/antirez-compat-audit` at
`6d0098a0f4ac60c3f13946e5d017f6e206ac168e`:

| Site file | Original in that branch | SHA-256 |
| --- | --- | --- |
| `data/q2-core-model-flow-2k8k.csv` | `docs/figures/q2-core-model-flow-2k8k.csv` | `319339b4964fea1d96667d02dfcb5fec1f6850894a71c9e739904869b7ee0bc1` |
| `data/q2-core-model-flow-2k8k-quality.json` | `docs/figures/q2-core-model-flow-2k8k-quality.json` | `0692edb1899bf328401d8567b00b2e44856a16fce3428732b7d1c0b6f2bd79b5` |
| `data/q2-counting-curve128.csv` | `docs/figures/q2-counting-curve128.csv` | `7936e157176ce65996f4d416eb4e6877ec123a372606c378422136cfba10c77c` |

The literary-prompt dataset has 20 original-weight GPU arms, with one sample
per arm, no warmup, model loading excluded. It uses exact 2K/4K/6K/8K
prefixes of *I promessi sposi*, Strix Halo/gfx1151 and IOMMU off. For one
user, the four C1 rows form the site's literary-prompt one-request campaign. For several users,
prefill is serialized and native decode is batched. C1 output matches the
saved single-user reference; C2–C8 output differs from C1, so batch output
equivalence is **not qualified**. See `docs/Q2-CORE-MULTI-2K8K.md` at the
source commit.

The full-context dataset has 176 measured combinations (112 Q2, 64 UD-Q4)
and a warmup row for each, 352 rows total. It uses an exact repeated counting
chat, IOMMU on, empty state at every point, 128 generated tokens, and one
measured repetition after one warmup. Q2 has 2K/4K/8K chunk settings; UD-Q4
has 2K. Identical physical prompts and matching continuations at common
frontiers are recorded, but this text does not establish broad quality. See
`docs/Q2-COUNTING-CURVE128.md` at the source commit. These results are not a
matched comparison against the literary-prompt run.

## Build information

The site leads with `make strix-halo`, now present on `develop` at the pin above
and originally implemented at `d415d8dfd132650b7d6927439ddea067de152f69`.
That target configures the verified pinned provider for gfx1151 and builds the
GPU-enabled server and native tools under `build/strix-halo/`. It does not
install packages, download weights or start a service. Its host-side build
contract tests pass; a new end-to-end HIP build was not run for this entry
point. The page keeps a separate advanced C17-only build command visibly
distinct from actual GPU inference. Python is not linked into or required to
run the server; historical Python test oracles are opt-in.

## Local check and publication

From this worktree, run `python3 -m http.server 8000 --bind 127.0.0.1` only
to preview this static site locally, then open `http://127.0.0.1:8000/`.
That preview command is unrelated to the LIE server runtime. A direct
`file://` visit may block CSV fetches.

GitHub Pages uses **Settings → Pages → Deploy from a branch → gh-pages →
/(root)**. The `.nojekyll` file makes GitHub serve the static files directly.
No custom domain is configured. GitHub's
[branch-publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
describe the repository setting.

## lie-agent documentation — October26,2026

`lie-agent.html` documents the private0.1.0-alpha.1: C17 project sessions,
compiled REMOTE/NATIVE inference, controlled tools/recovery, trusted TypeScript,
MCP client, CodeMode, finite discovery and SSE. The current runtime is20c48f921;
variant acceptance was integrated locally in develop695acc2a8 and the private
terminal fix in112c505b2. Public source/tag/package publication remains pending.

Both current variants pass8 final-source C17 task cases and7 retained
single-patch cases under the approved correctness/cost criterion:9 successful
patches,33 model requests,87,967 prompt/completion tokens. Both real-model tmux
pilots pass. Six archives pass final consumers and reproduce byte for byte with
the recorded target zlib1.3. The alpha's native scope is Linuxx86_64/gfx1150 and
the fixed image/model profile; unmodified Pop!_OS lacks ICU77. These fixtures
establish no broad coding ranking or general speed gain.

The owner separately authorized private installation. Its current postflight
passes variant identities, profiles/dependencies, terminal loss, two owned SSH
closures, same-folder session selection and same-owner reattach. A private
image-specific terminal helper has9 ticket/ownership tests; portable C archives
are unchanged. Installation starts no model, preserves the existing service
and removes its test sessions. Continuous discovery, checkpoints and the separate development candidate remain
excluded from the installed alpha. The October27 development snapshot below
supersedes the former LA13 transport-probe summary.

`data/lie-agent-variants-20261026.json` records current artifact identities,
acceptance and installation scope. `data/lie-agent-alpha1.json` preserves the
historical runtime-switching candidate. No raw private evidence, credentials,
models or package payloads are published by this documentation update.
The model catalog separates engine support, recipes and agent qualification;
Qwen3.6/Gemma4 recipes are not native inference support. Engine/client guides
retain their own reviewed baselines; this update does not rerun their probes.

The repository documentation separates user task guides, protocol references
and dated history. The site remains static HTML/CSS with local chart assets.

## lie-agent development snapshot — October27,2026

The development section of lie-agent.html describes source2600833b4 separately
from the installed private alpha: C17 authenticated remote control, connected-
agent leases/owner reconnect/inventory, journal-bound numerical checkpoints,
independent branches and recorded CodeMode continuation. Both build variants
compile locally with GCC Release without numerical providers. Nine native
checks pass normally and with ASan/UBSan. All158 regular files in the three
REMOTE component archives match the previously exercised runtime files;
consumer evidence is inherited after that comparison rather than rerun.

The capability record is data/lie-agent-development-20261027.json. Target builds,
original-model acceptance, target package lifecycle, SDK continuous discovery
and physical LAN remain open. This documentation snapshot changes no installed
alpha artifact, model support row or benchmark dataset. It publishes no private
host/path, credential, raw test log, source-transfer payload or package download.

Responsive documentation comparison tables override the global650px minimum so
the existing stacked layout can fit narrow screens. This shared rule is checked
on the five affected pages; benchmark data/option tables keep their own styles.

## Qwen Q2 and Q4 release measurements

The home preview and default explorer use the December 18 integrated Halo
walk on `e53de50f4`, with the December 5 release as the dashed reference.
The AR and MTP curves for original Antirez Q2/Q4 cover all 512 measured rows.
The Halo C8 and the Spark and Point C1/C8 checks have their own campaigns
because their inputs, hardware and timing definitions differ. Every catalog
entry links to the corresponding method and receipt. The December 5 and
November 29 campaigns remain selectable with their published files.

The source repository's `export_pages_december18.py` reads the sealed walk
receipts and published platform summaries to regenerate the two explorer
CSVs. Run it from the qualification worktree with `evidence`,
`docs/development/validation`, this site's `data/` directory and `--check`
to compare existing files byte for byte.

The [documentation entry point](docs.html#release-0-1-1-alpha) includes the
engine release notes. The former standalone URL forwards to that section.


[`qwen-q2-q4-release-20261129.html`](qwen-q2-q4-release-20261129.html) renders the verified original Antirez Strix Halo
results in AR and MTP. The two CSVs in `data/` contain all 512 single-user
frontiers and all 40 concurrent samples. The companion receipt links to the
frozen plans, build identities and closure digests. The older explorer
campaigns keep their own input and timing rules.
