# SPDX-License-Identifier: MIT
"""Self-contained checks shared by the independent remote and replay reviewers."""


def stages(trace, census, submitted):
    def require(ok):
        if not ok:
            raise ValueError("invalid construction trace")

    require(census[2:4] == [34002, 2870658955272270130] and 8 <= len(trace) <= 64)
    labels = []
    for i, row in enumerate(trace):
        require(len(row) == 19 and row[0] == i and isinstance(row[1], str)
                and all(type(x) is int and x >= 0 for x in row[2:]))
        require(row[2] <= row[3] and row[10] > 0 and row[13] >= row[14] >= row[15])
        if i:
            prev = trace[i-1]
            require(prev[3] <= row[2] and all(x <= y for x, y in zip(prev[11:], row[11:])))
        for k, size in [(4, 34002), (7, 4096)]:
            missing, lost, gained = row[k:k+3]
            earlier = trace[i-1][k] if i else missing
            require(lost <= size-earlier and gained <= earlier and
                    missing == earlier+lost-gained and missing <= size)
            if not i:
                require(lost == gained == 0)
        labels.append(row[1])
    require(labels[:2] == ['entry', 'device_begin'] and 'upload_finish' in labels)
    pos = 2
    while pos < len(labels) and labels[pos] == 'upload_finish':
        pos += 1
    require(labels[pos:pos+2] == ['device_end', 'executor_end'] and labels[-1] == 'issue')
    remaining = labels[pos+2:-1]
    require(bool(remaining) and remaining == ['sequence_begin', 'sequence_end']*(len(remaining)//2))
    require(census[5] <= trace[0][2] and trace[-2][3] <= census[6] <= census[7] <=
            trace[-1][2] <= trace[-1][3] <= submitted)
    require(trace[0][4] == sum(census[10:14]) and trace[-1][4] == sum(census[10:12]+census[14:16]))
    require(sum(s[5] for s in trace) >= sum(census[14:16]) and
            sum(s[6] for s in trace) >= sum(census[12:14]))
    return trace
