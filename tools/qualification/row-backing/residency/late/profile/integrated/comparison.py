# SPDX-License-Identifier: MIT
"""Compare the timed arms separately from the control observations."""
from statistics import median

from integrated_review import CROSS, require


def delta(base, trial):
    require(len(base) == len(trial) == 2 and all(x > 0 for x in (*base, *trial)), "matched pair")
    changes = [100 * (t / b - 1) for b, t in zip(base, trial)]
    return dict(base_median=median(base), trial_median=median(trial),
                base_range=[min(base), max(base)], trial_range=[min(trial), max(trial)],
                paired_change_pct=changes, faster_in_both=all(x > 0 for x in changes))


def difference(left, right, end):
    require(len(left) == len(right) == 128, "TG128 control")

    def boundary(ids):
        return ids.index(end) if end in ids else len(ids)

    mismatch = [i for i in range(len(left)) if left[i] != right[i]]
    first = mismatch[0] if mismatch else None
    return dict(first_difference_zero_based=first, different_positions=len(mismatch),
                first_ids=None if first is None else [left[first], right[first]],
                tokens_before_end=[boundary(left), boundary(right)],
                same_visible_prefix=left[:boundary(left)] == right[:boundary(right)])


def measure(rows, outputs, end, arms):
    """Treat the fixed-length throughput stream separately from natural chat."""
    rates = {}
    diagnostics = {}
    for arm in arms:
        probe = rows["probe-" + arm]
        names = [f"walk-{arm}-{pair}" for pair in ("a", "b")]
        for name in names:
            row = rows[name]
            rates[name] = dict(pp=10240e9 / row["pp_ns"], tg=128e9 / row["tg_ns"])
        diagnostics[arm] = dict(
            stable_ids=len({probe["output_sha256"], *(rows[n]["output_sha256"] for n in names)}) == 1,
            repeat=difference(*(outputs[n] for n in names), end),
            observer=difference(outputs["probe-" + arm], outputs[names[0]], end))

    def pair(left, right):
        def series(arm, phase):
            return [rates[f"walk-{arm}-{i}"][phase] for i in ("a", "b")]

        return dict(**{phase: delta(series(left, phase), series(right, phase)) for phase in ("pp", "tg")},
                    output=[difference(outputs[f"walk-{left}-{i}"], outputs[f"walk-{right}-{i}"], end)
                            for i in ("a", "b")])

    # These are wall-clock phase bounds. A call may emit several IDs.
    # Do not interpret the ratio as kernel time or whole-request latency.
    cost = {}
    for name in rates:
        row = rows[name]
        require(row["calls"] > 0, "missing decode calls")
        cost[name] = dict(pp_plus_tg_ms=(row["pp_ns"] + row["tg_ns"])*1e-6,
                          tg_ms_per_call=row["tg_ns"]*1e-6 / row["calls"],
                          accepted_fraction=row["accepted"]/row["drafted"] if row["drafted"] else None)
    return dict(timed_tps=rates, phase_cost=cost, within_arm=diagnostics), pair


def compare(rows, outputs, end):
    results, pair = measure(rows, outputs, end, CROSS)
    results["trial_vs_base"] = {m: pair(m+"-base", m+"-trial") for m in ("ar", "mtp")}
    results["mtp_vs_ar"] = {p: pair("ar-"+p, "mtp-"+p) for p in ("base", "trial")}
    return results
