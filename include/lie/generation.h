/* SPDX-License-Identifier: MIT */
#ifndef LIE_GENERATION_H
#define LIE_GENERATION_H
#include "lie/flow.h"
#include "lie/io.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Internal asynchronous execution contract. Separate from completed-call ABI 2.
 * Every callback belongs to the device owner. No HTTP or upstream model types.
 * The copied descriptor/context/shared I/O outlive the borrowing generator. */
#define LIE_EXECUTION_ABI 3u
typedef enum { LIE_EXECUTION_DECODE,LIE_EXECUTION_PREFILL,LIE_EXECUTION_PREFILL_STATE } lie_execution_mode;
typedef enum { LIE_EXECUTION_IDLE,LIE_EXECUTION_RUNNABLE,LIE_EXECUTION_WAIT_IO,LIE_EXECUTION_WAIT_DEVICE,LIE_EXECUTION_READY,LIE_EXECUTION_FAILED,LIE_EXECUTION_RETIRED } lie_execution_phase;
typedef struct { lie_execution_phase phase;lie_status outcome;uint64_t ticket;uint32_t position,rows;lie_error error; } lie_execution_state;
typedef enum { LIE_LOGITS_BF16,LIE_LOGITS_F32,LIE_LOGITS_TOKEN } lie_logits_format;
typedef struct { const void *data;uint32_t count;lie_logits_format format; } lie_execution_logits;
typedef struct {
    uint32_t abi_version,struct_bytes,vocab,capacity,max_rows;
    void *context;lie_io *io;
    lie_status (*snapshot)(void *,lie_execution_state *,lie_error *);
    /* accepted=0 means bounded I/O pressure, no mutation/borrow, retry after I/O
     * retirement. accepted=1 copies input and returns a nonzero monotonic ticket.
     * An error may retain partial work; retire must establish quiescence.
     * PREFILL_STATE requests only candidate state; no logits consumer follows.
     * Providers may compute unnecessary logits, but must preserve state/error/
     * cancellation semantics. READY still requires completed device validation. */
    lie_status (*begin)(void *,const int32_t *,uint32_t rows,uint32_t mode,uint64_t *ticket,uint32_t *accepted,lie_error *);
    lie_status (*advance)(void *,uint64_t,lie_error *);
    lie_status (*cancel)(void *,uint64_t,lie_error *);
    lie_status (*logits)(void *,uint64_t,lie_execution_logits *,lie_error *);
    /* READY only, once per window. Discard returns IDLE. Accept may return
     * IDLE synchronously or admit an irrevocable asynchronous commit in
     * RUNNABLE/WAIT_IO/WAIT_DEVICE, retaining old ticket/position/rows. Advance
     * then reaches IDLE with position advanced/rows0. Cancel during admission
     * cancels delivery, never rollback/replay; retire must drain that commit.
     * Generator retains the sampled token/credit and publishes only at IDLE.
     * Existing synchronous providers preserve their behavior and layout. */
    lie_status (*resolve)(void *,uint64_t,uint32_t accept,lie_error *);
    /* Failed work cleanup only, never inference retry. done=1 proves no live
     * input/device/I/O consumer. May drain on failure; retained errors can retry.
     * done=0 returns RUNNABLE, WAIT_IO or WAIT_DEVICE as the next cleanup phase. */
    lie_status (*retire)(void *,uint32_t *done,lie_execution_phase *wait,lie_error *);
    int (*fd)(void *,unsigned); /* borrowed device notice/watchdog, kinds 0/1 */
    /* Optional idle/zero-position configuration, no forward or publication.
     * selected=1 permits READY to return an immutable int32[1] TOKEN loan
     * sampled with these copied settings at position+rows. selected=0 retains
     * the full host-row contract. Invalid/error leaves configuration unchanged.
     * Numerical sampling completes inside the same device readiness boundary. */
    lie_status (*sampling)(void *,const lie_sampling *,uint32_t *selected,lie_error *);
} lie_execution;
#define LIE_EXECUTION_PROMPT_WINDOW_ABI 1u
/* Additive prompt-piece capability; existing execution ABI3/layout is intact.
 * Copied descriptor/context/wake outlive the generator. next is the actual
 * following physical prompt piece, bounded by max_rows; empty for final prompt
 * and decode. Provider copies any IDs/keys before returning. accepted0 grants
 * no inference ticket, state mutation or caller-buffer loan. Validated shared
 * read-ahead work may already exist under owned immutable keys. Every I/O lane
 * used by this provider publishes completion/exit to this shared wake. */
typedef struct {
    uint32_t abi_version,struct_bytes;void *context;lie_wake *read_wake;
    lie_status (*begin)(void *,const int32_t *,uint32_t rows,uint32_t mode,
                        const int32_t *next,uint32_t next_rows,uint64_t *,uint32_t *accepted,lie_error *);
} lie_execution_prompt_window;
#define LIE_EXECUTION_ADMISSION_ABI 1u
/* Additive whole-request resource admission; execution ABI3 is unchanged.
 * Copied provider/context outlive the generator. Called exactly once after
 * output credit grants the first dispatch, before any prompt piece begins.
 * Creation and waiting without credit perform no admission. Callback sees the
 * complete physical prompt length and requested output count, never a chunk.
 * Success prepares resources without accepted position/history or token output.
 * Errors may retain partial backend work: execution.retire must establish
 * quiescence. Admission allocation/native-free can synchronize internally;
 * no inference worker is created by the controller. */
typedef struct {
    uint32_t abi_version,struct_bytes;void *context;
    lie_status (*prepare)(void *,uint32_t prompt_tokens,uint32_t max_outputs,lie_error *);
} lie_execution_admission;
#define LIE_GENERATION_STOP_IDS 16u
typedef struct {
    lie_sampling sampling;
    uint32_t max_tokens,stop_count,keep_prefill_logits; /* 0: last prompt chunk only; 1: every chunk, for comparison */
    int32_t stop_ids[LIE_GENERATION_STOP_IDS];
    size_t memory_budget_bytes; /* generator metadata/prompt plus sampler */
} lie_generator_options;
typedef struct lie_generator lie_generator;
typedef enum { LIE_GENERATOR_RUNNABLE,LIE_GENERATOR_WAIT_CREDIT,LIE_GENERATOR_WAIT_IO,LIE_GENERATOR_WAIT_DEVICE,LIE_GENERATOR_RETAINED,LIE_GENERATOR_DONE } lie_generator_phase;
typedef enum { LIE_GENERATOR_NONE,LIE_GENERATOR_STOP,LIE_GENERATOR_LENGTH,LIE_GENERATOR_CANCEL,LIE_GENERATOR_ERROR } lie_generator_finish;
/* Native C core frame, not text/wire bytes. position counts absorbed input;
 * this sampled token is pending input for a subsequent forward. */
typedef struct { int32_t token;uint32_t position;uint64_t ordinal; } lie_generator_token;
typedef struct {
    lie_generator_phase phase;lie_generator_finish finish;lie_status outcome;
    uint32_t prompt_tokens,prefilled,position,output_tokens,sampled_tokens;
    uint32_t prefill_windows,decode_windows,active,reserved;
    int32_t pending_token;lie_error error;
} lie_generator_state;
/* Creator-only; copies physical prompt and options, borrows empty ACTIVE flow
 * and idle zero-position execution. Flow frame capacity must fit the token type.
 * Failure before success leaves flow/model untouched. No worker thread created. */
lie_status lie_generator_create(const lie_execution *,const int32_t *,uint32_t,const lie_generator_options *,lie_flow *,lie_generator **,lie_error *);
/* Same copied prompt and generation/credit/commit semantics, with an optional
 * separately validated current+next-piece provider. No new thread or callback
 * at creation. Provider context must match the exact execution context. */
lie_status lie_generator_create_window(const lie_execution *,const lie_execution_prompt_window *,const int32_t *,uint32_t,const lie_generator_options *,lie_flow *,lie_generator **,lie_error *);
/* Required admission provider, optional current+next prompt-piece provider.
 * Both are validated before ordinary generator creation/configuration. */
lie_status lie_generator_create_admitted(const lie_execution *,const lie_execution_prompt_window *,const lie_execution_admission *,const int32_t *,uint32_t,const lie_generator_options *,lie_flow *,lie_generator **,lie_error *);
/* One bounded dispatch/completion/postprocessing transition. Drains this flow's
 * WORK_READY notice only. Shared reactor drains each distinct lie_io BEFORE
 * advancing all interested generators. Output consumer owns OUTPUT_READY drain.
 * External cancellation uses lie_flow_cancel and its existing lifetime rules. */
lie_status lie_generator_advance(lie_generator *,lie_error *);
lie_status lie_generator_snapshot(lie_generator *,lie_generator_state *,lie_error *);
lie_io *lie_generator_io(const lie_generator *);
/* Borrowed common notice; drain each distinct wake BEFORE advancing all its
 * generators. Legacy provider returns NULL. fd(kind3) selects this wake while
 * WAIT_IO when the capability is present; existing shared I/O remains borrowed. */
lie_wake *lie_generator_read_wake(const lie_generator *);
/* kind0 flow WORK_READY (always), kind1/2 device FDs only while WAIT_DEVICE;
 * kind3 shared I/O FD only while WAIT_IO. Never close/write a borrowed FD. */
int lie_generator_fd(const lie_generator *,unsigned);
/* DONE and no reservation/window required; leaves borrowed flow/executor alive.
 * RETAINED means cleanup failed; retry advance for retirement, never inference. */
lie_status lie_generator_close(lie_generator **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
