<!-- SPDX-License-Identifier: MIT -->
# Kyojin mpw2x live-tile specialization for original IQ2

The selected original GLM IQ2_XXS gate/up prefill kernel has an eight-token-tile
BM128/BN128 body. It computes `live_tok_tiles` once per expert CTA, then guards
each unrolled token tile in every K stage. The earlier selected-bin profile
attributes 6.382 seconds per physical-16K request to routed IQ2; it predates
the latest 481.909-tok/s sparse-PV composition.

Pinned Kyojin `mpw2x` [source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L1024)
has an optional `OPT32` mode. It selects separate K loops for 6, 7 or 8 live
row groups outside the K loop, retaining a dynamic fallback. The
[local prototype patch](../experiments/glm53-iq2-live-tiles-mpw2x.patch)
applies the same control-flow idea to LIE's *original* IQ2_XXS reader and
existing eight-token-tile output. It does not import EXL3 decoding or alter
the model representation.

The prototype compiled with GPU visibility masked for gfx1151. Its
[static receipt](../config/glm53-iq2-live-tiles-static-20261013-r1.json)
shows the selected IQ2 device body grows from 19,792 to 30,288 bytes and
143 to 256 VGPR/thread, without reported spills. The 32→116 static WMMA
count includes all four mutually exclusive branch bodies; it is **not** the
executed WMMA count. The generic-lambda form also changes four other routed
device bodies, although they keep their original runtime loop. That prevents
attributing a whole-model comparison solely to IQ2 specialization.

Next, isolate the selected IQ2 body from the other routed instantiations and
record the actual 6/7/8-tile occupancy histogram in a separate diagnostic.
Then test the isolated variant at canonical physical-16K C1 and compare
prefill and ordinary decode separately. The current patch is a retained
prototype, not an enabled option or a measured regression. Kyojin also keeps
`mpw2x` opt-in; its published throughput cannot be assigned to this one mode.
