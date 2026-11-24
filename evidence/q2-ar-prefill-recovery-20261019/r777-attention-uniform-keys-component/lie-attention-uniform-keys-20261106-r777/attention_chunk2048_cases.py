# SPDX-License-Identifier: MIT
"""Extra graph witnesses; every original case and timing sample is retained."""
import copy


def extended_specs(original):
    assert len(original)==23 and [s['index'] for s in original]==list(range(23))
    assert all('bounded_FP64' not in s for s in original)
    out=copy.deepcopy(original)
    for start in (6144,129024):
        for _ in range(3):
            index=len(out)
            out.append(dict(index=index,n=2048,start=start,pattern=2,selected=512,
                            seed=0x9e3779b9 ^ index,gate=True,graph=True,
                            timed=False,bounded_FP64=True))
    assert out[:23]==original and len(out)==29
    return out
