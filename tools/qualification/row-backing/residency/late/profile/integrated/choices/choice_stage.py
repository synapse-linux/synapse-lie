# SPDX-License-Identifier: MIT
"""Same bounded diagnostic export as the shared MTP probe, with one client."""
import screen

LABEL = "g01-q4-choice-12k-20261217-r1"


def stage():
    spec = screen.stage().split("def turn_over(", 1)[0]
    return (spec.replace(screen.LABEL, LABEL).replace("30064767997", "30064769414")
            .replace("72 << 20", "64 << 20").replace("3 << 10", "1600"))
