/* SPDX-License-Identifier: MIT */
/* Private one-pool C1 experiment. The PP comparison has already validated
 * and opened both files. Use the same lease until the reader joins. */
enum dual_policy { BASE, PROBE, SELECT_HIT };
static enum dual_policy policy;
static unsigned char *plain;
static int plain_fd;
typedef struct {
    uint64_t start, finish;
    unsigned alternate, recheck, selected;
} dual_sample;
static dual_sample decisions[PAGE_TICKETS][PAGE_JOBS];

static void dual_init(const lie_row_reader *r) {
    const char *mode = getenv("G01_DUAL");
    if (!mode || !r->pp.view || !r->pp.backing.reused || origin != SOURCE_START ||
        extent != SOURCE_BYTES || plain || r->pp.backing.descriptor < 0) abort();
    if (!strcmp(mode, "base")) policy = BASE;
    else if (!strcmp(mode, "probe")) policy = PROBE;
    else if (!strcmp(mode, "select")) policy = SELECT_HIT;
    else abort();
    plain_fd = r->pp.backing.descriptor;
    plain = mmap(NULL, extent, PROT_NONE, MAP_PRIVATE, plain_fd, 0);
    if (!plain || plain == MAP_FAILED) abort();
    fprintf(stderr, "G01_DUAL_MODE %s\n", mode);
}

static void dual_check(const clock_batch *b, const page_sample *s) {
    dual_sample *sample = &decisions[b->generation-1][b->first];
    const uint64_t at = s->offset - origin;
    const uint64_t start = at / PAGE * PAGE;
    const size_t size = (size_t)(at-start) + 320;
    const unsigned full = size > PAGE ? 3u : 1u;
    if (policy == BASE || s->before == full) return;
    /* The masks are snapshots. A second original hit wins. No polling,
     * faults to populate the view or assumptions about later eviction. */
    unsigned char mask[2] = {0, 0};
    sample->start = monotonic_ns();
    if (mincore(plain + start, size, mask)) abort();
    sample->alternate = (mask[0] & 1u) | ((mask[1] & 1u) << 1);
    sample->recheck = pages_mask(s->offset);
    sample->finish = monotonic_ns();
    sample->selected = policy == SELECT_HIT && sample->alternate == full &&
                       sample->recheck != full;
}

static void dual_retire(void) {
    if (!plain || munmap(plain, extent)) abort();
    plain = NULL;
    for (size_t k = 0; k < ticket_count; ++k) {
        if (tickets[k].rows == 32768) continue;
        for (size_t i = 0; i < tickets[k].jobs; ++i) {
            const dual_sample *d = &decisions[k][i];
            fprintf(stderr, "G01_DUAL [%zu,%zu,%" PRIu64 ",%" PRIu64 ",%u,%u,%u]\n",
                    k+1, i, d->start, d->finish, d->alternate, d->recheck, d->selected);
        }
    }
}
