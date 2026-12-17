# SPDX-License-Identifier: MIT
"""Same-build control for narrower Q2 target pairs, with serial prompt grants."""
from copy import deepcopy
import inspect

import c8_width_probe
from c8_width_result import verify_transition
from report import check

FLAG = "LIE_DIAG_QWEN_GDN_NARROW"
ORDER = ("q2-mtp-1-probe", "q2-mtpnarrow-1-probe", "q2-mtpnarrow-2-probe", "q2-mtp-2-probe")


def commands(base, path, label):
    """Reuse the balanced comparison's MTP probe for both arms."""
    control = c8_width_probe.commands(base, path, label)
    jobs = [control[0]]
    for name in ORDER:
        item = deepcopy(control[2])
        original = item["name"]
        check(item["argv"].count(item["argv"][item["argv"].index("--output")+1]) == 1
              and FLAG not in item["env"], "unrecognized MTP control")
        item["argv"] = [s.replace(original + ".jsonl", name + ".jsonl") for s in item["argv"]]
        item["name"] = name
        item["env"][FLAG] = "1" if "narrow" in name else "0"
        jobs.append(item)
    return jobs


def finish_review(root, pin, trials, probes):
    check(tuple(probes) == tuple(trials) == ORDER, "wrong MTP order")
    counts = {}
    reference = probes[ORDER[0]]
    for name, events in probes.items():
        lines = (root/(name+".stderr")).read_text().splitlines()
        counts[name] = verify_transition(lines, "narrow" in name)
        check(events["gaps"] == [1]*7 and events["routes"] == [[36, 0, 46, 46]]*32,
              "changed cold path")
        check(events["frontiers"] == reference["frontiers"] and events["widths"] == reference["widths"],
              "changed prompt or batch widths")
        check(trials[name]["exact_rows"] == 8 and trials[name]["drafts_match"] and
              trials[name]["counts"] == trials[ORDER[0]]["counts"], "changed output or speculation")
    return dict(plan_sha256=pin, trials=trials, probes=probes, paired_calls=counts)


def reviewer(previous):
    """Emit a standalone CPU check from the audited width review, including the clock fix."""
    source = c8_width_probe.corrected_reviewer(previous)
    check(source.count("def finish_review(") == 1 and source.count('if __name__ == "__main__":') == 1,
          "unexpected review layout")
    return (source[:source.index("def finish_review(")] + 'import re\nORDER = ' + repr(ORDER) + '\n\n' +
            inspect.getsource(verify_transition) + '\n\n' + inspect.getsource(finish_review) + '\n\n' +
            source[source.index('if __name__ == "__main__":'):])
