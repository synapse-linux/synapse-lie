/* SPDX-License-Identifier: MIT */
/* Feed archived physical IDs to the production detector. No model is opened. */
#include "lie/token_loop.h"
#include <inttypes.h>
#include <stdio.h>

int main(int argc, char **argv) {
  lie_loop_options options;
  lie_loop_options_init(&options);
  if (argc != 2 || lie_loop_option_set(&options, "--loop-max-period", argv[1]) != 1)
    return 2;
  /* The caller supplies native-endian uint32 counts followed by int32 IDs. */
  for (size_t row = 0;; ++row) {
    uint32_t counts[2];
    size_t n = fread(counts, 1, sizeof(counts), stdin);
    if (!n && feof(stdin)) return 0;
    if (n != sizeof(counts) || counts[0] > 1048576 || counts[1] > counts[0]) return 2;
    lie_loop_detector *d = lie_loop_detector_create(&options);
    if (!d) return 2;
    for (uint32_t i = 0; i < counts[0]; ++i) {
      int32_t id;
      if (fread(&id, sizeof(id), 1, stdin) != 1 || id < 0) {
        lie_loop_detector_destroy(d);
        return 2;
      }
      if (lie_loop_detector_feed(d, id, i < counts[1])) {
        lie_loop_report report;
        lie_loop_report_init(&report);
        if (!lie_loop_detector_snapshot(d, &report)) {
          lie_loop_detector_destroy(d);
          return 2;
        }
        printf("%zu %" PRIu64 " %" PRIu64 " %u %u\n", row, report.start_offset,
               report.detected_at, report.period_tokens, (unsigned)report.reasoning);
      }
    }
    lie_loop_detector_destroy(d);
  }
}
