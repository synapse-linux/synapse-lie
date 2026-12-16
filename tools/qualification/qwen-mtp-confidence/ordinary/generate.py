#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the unmodified reader without replacing its source descriptor."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from row_clock.instrument import instrument


def generate(raw):
    source = instrument(raw)
    service = (HERE.parent / "primary_hint/observe.inc").read_text()
    # Keep worker accounting and row signatures. No advice branch in this build.
    start = service.index("        /* The first row")
    end = service.index("    }\n    s->finished", start)
    service = service[:start] + service[end:]
    if "posix_fadvise" in service:
        raise ValueError("review worker accounting")
    service = service.replace("lie_row_reader *r, const row_job *jobs", "const row_job *jobs")

    def change(site, replacement):
        nonlocal source
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, replacement)

    change("static void clock_report(void) {", service + '\n' +
           (HERE / 'residency.inc').read_text() + '\nstatic void clock_report(void) {\n    service_report();')
    change("    q->submitted_ns = monotonic_ns();",
           "    survey_jobs(r, q);\n    q->submitted_ns = monotonic_ns();")
    change("        current_batch->start = monotonic_ns();", """        struct rusage before;
        if (getrusage(RUSAGE_THREAD, &before)) abort();
        current_batch->start = monotonic_ns();
        service_begin(jobs, n);""")
    change("        current_batch->end = monotonic_ns();",
           "        current_batch->end = monotonic_ns();\n        service_end(&before);")
    return source


def wrap(text):
    call = "    int rc = __real_main(argc, argv);"
    if text.count(call) != 1:
        raise ValueError("review the entry point")
    text = text.replace("#include <dlfcn.h>", "#include <dlfcn.h>\n#include <fcntl.h>\n#include <unistd.h>\n#include <string.h>")
    return text.replace(call, """
    if (argc == 2 && !strcmp(argv[1], "--build-info")) return __real_main(argc, argv);
    if (argc < 5 || strcmp(argv[3], "--model")) abort();
    extern void g01_start(int), g01_finish(void);
    int descriptor = open(argv[4], O_RDONLY);
    g01_start(descriptor);
    if (close(descriptor)) abort();
    int rc = __real_main(argc, argv);
    if (!rc) g01_finish();""")


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out:
        out.write(generate(Path(sys.argv[1]).read_bytes()))
    if len(sys.argv) == 4:
        intervals = HERE.parent / "seed_peers/ple-intervals.c"
        with Path(sys.argv[3]).open("x") as out:
            out.write(wrap(intervals.read_text()))
