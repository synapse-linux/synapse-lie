# SPDX-License-Identifier: MIT
"""Validate actual recorded native/original callback timings; no model arithmetic."""


def request_timing(backend, row):
    if backend not in ('native', 'original-v061'):
        raise ValueError('Unknown timing backend')
    count, prompt = row['outputs'], row['prompt_tokens']
    times = row['token_ns']
    prefill = row['prefill_to_sample_ns']
    if type(count) is not int or count < 2 or type(prompt) is not int or prompt <= 0 or len(times) != count:
        raise ValueError('Complete callback count differs')
    if type(prefill) is not int or prefill <= 0 or any(type(x) is not int or x <= 0 for x in times):
        raise ValueError('Timing boundaries must be positive integer nanoseconds')
    if any(a > b for a, b in zip(times, times[1:])) or times[0] < prefill:
        raise ValueError('Callback timings are inconsistent')
    interval = times[-1] - times[0]
    if interval <= 0:
        raise ValueError('First-to-last output interval is empty')
    if backend == 'native':
        if row['ttft_ns'] != times[0] or row['last_output_ns'] != times[-1]:
            raise ValueError('Native callback/frontier timing differs')
    elif row['inter_output_ns'] != interval or prefill != times[0]:
        raise ValueError('Original callback/frontier timing differs')
    # The original record has no ttft_ns key. Its actual first callback time
    # provides the same quantity without inventing a measurement.
    return {'prefill_to_sample_ns': prefill, 'inter_output_ns': interval,
            'ttft_ns': times[0], 'ttft_source': 'token_ns[0]',
            'prefill_token_s': prompt * 1e9 / prefill,
            'decode_token_s': (count - 1) * 1e9 / interval}
