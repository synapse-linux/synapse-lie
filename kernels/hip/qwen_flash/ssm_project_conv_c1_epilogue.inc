// SPDX-License-Identifier: MIT
// Each one-row projection CTA owns the same channel in all history planes.
const unsigned channel = blockIdx.x;
if (channel < kChannels) {
    const float h0 = history[channel];
    const float h1 = history[kChannels + channel];
    const float h2 = history[2 * kChannels + channel];
    const float4 taps = reinterpret_cast<const float4*>(conv_weights)[channel];
    convolved[channel] = lie::qwen_hip::scalar::SsmConv4Value(taps, h0, h1, h2, sum);
    history[channel] = h1;
    history[kChannels + channel] = h2;
    history[2 * kChannels + channel] = sum;
} else {
    output[channel] = sum;
}
