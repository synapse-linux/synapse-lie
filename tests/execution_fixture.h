/* SPDX-License-Identifier: MIT */
#ifndef LIE_EXECUTION_FIXTURE_H
#define LIE_EXECUTION_FIXTURE_H
#include <stdbool.h>
enum { EXEC_FIXTURE_OK,EXEC_FIXTURE_BAD_BUDGET,EXEC_FIXTURE_BAD_KEY,
    EXEC_FIXTURE_SUBMIT_FAILURE,EXEC_FIXTURE_POLL_FAILURE,EXEC_FIXTURE_REPLAY,
    EXEC_FIXTURE_BAD_FRONTIER,EXEC_FIXTURE_BAD_READY_FD,EXEC_FIXTURE_SMALL_WINDOW };
typedef struct {
    unsigned staged_opens,models_closed,models_live,allocations,releases,events_live,calls_live;
    unsigned begin[2],windows[2],weight_checks,cancel,drain,release,admit,progress,reads_waiting;
    unsigned waiting[16];
} execution_fixture_counts;
void execution_fixture_reset(unsigned parts,unsigned fault);
execution_fixture_counts execution_fixture_snapshot(void);
void execution_fixture_hold(unsigned tag,bool);
void execution_fixture_hold_decode(unsigned tag,bool);
void execution_fixture_hold_copies(bool);
void execution_fixture_hold_reads(bool); /* Linked only in the wrapped unit fixture. */
#endif
