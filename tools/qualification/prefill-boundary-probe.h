/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_PREFILL_BOUNDARY_PROBE_H
#define LIE_QUALIFY_PREFILL_BOUNDARY_PROBE_H
#ifdef __cplusplus
extern "C" {
#endif
/* Qualification only. The unchanged client owns all model/GPU work.
 * Calls are C1 owner-serialized; unexpected overlap poisons the evidence,
 * never changes a forwarded numerical or preparation result. */
int lie_diag_prefill_run(int, char **, int (*client_main)(int, char **));
#ifdef __cplusplus
}
#endif
#endif
