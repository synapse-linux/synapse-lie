#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Give the clocked C1 reader a fresh PLE page cache on a shared extent."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from row_clock.instrument import instrument


def generate(raw):
    source = instrument(raw)
    helper = (HERE.parents[1] / "row-backing/cold/private.inc").read_bytes()
    if hashlib.sha256(helper).hexdigest() != "8bd67dec305198a53b16660af8b77f1203673570b40cb77afc44f4a42794c128":
        raise ValueError("review the reflink and residency checks")
    shared = helper[helper.index(b"static bool cold_empty("):helper.index(b"static bool cold_start(")]
    declarations = r"""
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#ifdef G01_SMALL_FIXTURE
#define SOURCE_BYTES UINT64_C(40960)
static bool expected_offset(uint64_t offset) { return offset == PAGE; }
#else
#define SOURCE_BYTES UINT64_C(102400491520)
static bool expected_offset(uint64_t offset) {
    return offset == UINT64_C(44806635520) || offset == UINT64_C(74879795200);
}
#endif
"""
    # Keep the existing read-only reopen, access advice, counters and retirement.
    # An unexpected reader, failed reflink or warm page invalidates the run.
    anchor = "static atomic_uint_fast64_t instances = 1;"
    path = '    snprintf(path, sizeof(path), "/proc/self/fd/%d", o->descriptor);'
    failure = "    if (r->fd < 0) {\n        return failed_creation(r, out, LIE_ROW_IO);\n    }"
    for site in (anchor, path, failure):
        if source.count(site) != 1:
            raise ValueError(site)
    source = source.replace(anchor, declarations + shared.decode() + anchor)
    source = source.replace(path, r"""    if (sysconf(_SC_PAGESIZE) != PAGE || !expected_offset(o->offset) ||
        o->encoding != LIE_WEIGHT_ENCODING_BF16 || o->elements != 160 ||
        row_bytes != 320 || o->rows * row_bytes != SOURCE_BYTES)
        return failed_creation(r, out, LIE_ROW_INVALID);
    uint64_t inode = 0;
    int view_fd = cold_view(o->descriptor, o->offset, &inode);
    if (view_fd < 0)
        return failed_creation(r, out, LIE_ROW_IO);
    snprintf(path, sizeof(path), "/proc/self/fd/%d", view_fd);""")
    return source.replace(failure, r"""    struct stat view;
    if (close(view_fd) || r->fd < 0 || fstat(r->fd, &view) ||
        view.st_ino != inode || view.st_dev != st.st_dev || view.st_nlink)
        return failed_creation(r, out, LIE_ROW_IO);
    fprintf(stderr, "G01_COLD_PRIMARY [%" PRIu64 ",%" PRIu64 ",%" PRIu64
            ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u]\n",
            (uint64_t)st.st_dev, (uint64_t)st.st_ino, inode, (uint64_t)o->offset,
            SOURCE_BYTES, SOURCE_BYTES / PAGE, (unsigned)r->info.direct);""")


if __name__ == "__main__":
    result = generate(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open("x") as output:
        output.write(result)
