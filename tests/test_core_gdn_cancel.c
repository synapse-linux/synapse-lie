/* SPDX-License-Identifier: MIT */
/* Real C17 core, pair metadata and resource retirement. The executor,
 * stream and two compact updates are synthetic. No GPU or model forward. */
#include "lie/core.h"
#include "lie/gpu_resources.h"
#include "lie/mtp.h"
#include "lie/qwen_gdn_pair.h"
#include "fake_executor.h"

#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { WIDTH = 8288, USERS = 8 };
static atomic_bool at_commit, resume;
static struct pair_fixture {
    lie_sequence *sequence;
    lie_qwen_gdn_pair pair;
    lie_gpu_resources *owner;
    lie_qwen_linear_state layer;
    float live, conv, prior;
    unsigned issued, drains, released, failures;
} victim;

static void tick(void) {
    struct timespec delay = {0, 1000000};
    nanosleep(&delay, NULL);
}

static lie_status allocate(void *ctx, const lie_gpu_resource_request *req,
                           void **out, lie_error *e) {
    (void)ctx; (void)e;
    assert(req->kind == LIE_GPU_DEVICE && req->bytes == 2*WIDTH*sizeof(float));
    *out = calloc(1, req->bytes);
    assert(*out);
    return LIE_OK;
}

static lie_status unused_zero(void *ctx, lie_gpu_resource_kind kind, void *p,
                              size_t n, void *stream, bool async, lie_error *e) {
    (void)ctx; (void)kind; (void)p; (void)n; (void)stream; (void)async; (void)e;
    assert(false);
    return LIE_INVALID;
}

static lie_status drain(void *ctx, void *stream, lie_error *e) {
    assert(ctx == &victim && stream == ctx && victim.sequence && victim.pair.pending == 2);
    assert(!victim.released && !victim.pair.issued && victim.live == 1);
    assert(victim.layer.state_snapshots.rows[0][WIDTH] == 2);
    if (++victim.drains <= victim.failures) {
        if (e) snprintf(e->message, sizeof(e->message), "synthetic pair drain fault");
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}

static lie_status release(void *ctx, lie_gpu_resource_kind kind, void *p, lie_error *e) {
    (void)e;
    assert(ctx == &victim && kind == LIE_GPU_DEVICE && p == victim.layer.state_snapshots.rows[0]);
    assert(victim.drains == victim.failures+1 && !victim.released);
    ++victim.released;
    free(p);
    victim.layer.state_snapshots.rows[0] = NULL;
    return LIE_OK;
}

static void bind_victim(lie_sequence *sequence) {
    lie_gpu_resource_operations ops = {&victim, allocate, unused_zero, release, drain};
    lie_gpu_resource_options opts = {.abi_version=LIE_GPU_RESOURCES_ABI, .struct_bytes=sizeof(opts)};
    assert(lie_gpu_resources_open(0, &victim, &ops, &opts, &victim.owner, NULL) == LIE_OK);
    lie_gpu_resource_request req = {.kind=LIE_GPU_DEVICE, .bytes=2*WIDTH*sizeof(float)};
    void *bank = NULL;
    assert(lie_gpu_resources_take(victim.owner, &req, &bank, NULL) == LIE_OK);
    victim.sequence = sequence;
    victim.layer = (lie_qwen_linear_state){.state=&victim.live, .conv_state=&victim.conv,
        .state_snapshots.rows={bank}, .conv_snapshots.rows={&victim.prior}};
}

lie_status __real_lie_sequences_decode_mtp(lie_sequence *const *, const uint32_t *,
                                            size_t, lie_mtp_outcome *, lie_error *);
lie_status __wrap_lie_sequences_decode_mtp(lie_sequence *const *rows, const uint32_t *limits,
                                            size_t n, lie_mtp_outcome *out, lie_error *e) {
    lie_status rc = __real_lie_sequences_decode_mtp(rows, limits, n, out, e);
    assert(rc == LIE_OK);
    if (!victim.issued && n == 2) bind_victim(rows[1]);
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] != victim.sequence) continue;
        assert(n == 2+victim.issued && limits[i] == 2 && out[i].emitted == 2 && out[i].accepted == 1);
        assert(lie_qwen_gdn_pair_group_shape((uint32_t)n, (uint32_t)n*2, 16, 48, 128, 4));
        lie_qwen_rollback_rows views = {0};
        assert(lie_qwen_gdn_pair_begin(&victim.pair, &victim.layer, 1));
        assert(lie_qwen_gdn_pair_bind(&victim.pair, &victim.layer, &views));
        if (views.rows[1]) victim.live += *views.rows[1];
        *views.rows[0] = (float)++victim.issued;
        assert(lie_qwen_gdn_pair_finish(&victim.pair, 2));
        if (victim.issued == 2) {
            /* The second accepted pair is committed but not yet published. */
            atomic_store(&at_commit, true);
            while (!atomic_load(&resume)) tick();
        }
    }
    return rc;
}

lie_status __real_lie_sequence_close(lie_sequence **, lie_error *);
lie_status __wrap_lie_sequence_close(lie_sequence **s, lie_error *e) {
    if (*s == victim.sequence) {
        lie_status rc = lie_gpu_resources_close(&victim.owner, e);
        if (rc != LIE_OK) return rc; /* Core must keep the original sequence. */
        victim.sequence = NULL;
    }
    return __real_lie_sequence_close(s, e);
}

static void wait_core(lie_core *core, lie_core_state state) {
    for (unsigned i = 0; i < 5000; ++i) {
        lie_core_info info;
        lie_core_snapshot(core, &info);
        if (info.state == state) return;
        tick();
    }
    assert(!"core state deadline");
}

static lie_core_retirement_info retirement(lie_core *core) {
    lie_core_retirement_info info;
    lie_core_retirement_info_init(&info);
    assert(lie_core_retirement_snapshot(core, &info, NULL) == LIE_OK);
    return info;
}

static void cancel_pair(unsigned failures) {
    victim = (struct pair_fixture){.failures=failures};
    atomic_store(&at_commit, false);
    atomic_store(&resume, false);
    fake_calls_reset();
    lie_core_options options;
    lie_core_options_init(&options);
    options.model_path = options.mtp_model_path = ":fixture:";
    options.mtp_draft_tokens = 1;
    options.context = 128;
    options.chunk = 2;
    options.max_active = USERS;
    options.prefix_cache_bytes = 0;
    options.live_session_cache = options.cache_policy.enabled = false;
    lie_core *core = lie_core_create(&options);
    assert(core);
    wait_core(core, LIE_READY);
    lie_job *jobs[USERS] = {0};
    fake_barrier_arm_phase(FAKE_PREFILL);
    for (int i = 0; i < USERS; ++i) {
        lie_core_request req;
        lie_core_request_init(&req);
        int32_t tokens[] = {1, 10, 10, 10+i};
        req.kind = LIE_INPUT_TOKENS;
        req.tokens = tokens;
        req.token_count = 4;
        req.max_tokens = 8;
        assert(lie_core_submit(core, &req, &jobs[i]) == LIE_OK);
        if (!i) fake_barrier_wait();
    }
    fake_barrier_release();
    for (unsigned i = 0; !atomic_load(&at_commit) && i < 5000; ++i) tick();
    assert(atomic_load(&at_commit));
    lie_flow_state flow;
    assert(lie_flow_snapshot(lie_job_flow(jobs[1]), &flow) == LIE_FLOW_OK);
    assert(flow.published_tokens == 2 && flow.in_flight == 1 && !victim.drains);
    lie_job_cancel(jobs[1]);
    atomic_store(&resume, true);
    if (failures) {
        wait_core(core, LIE_FAILED);
    } else {
        for (unsigned i = 0; i < USERS; ++i) {
            lie_job_info info = {0};
            for (unsigned j = 0; j < 5000; ++j) {
                lie_job_snapshot(jobs[i], &info);
                if (info.retired) break;
                tick();
            }
            assert(info.retired && info.finish == (i == 1 ? LIE_FINISH_CANCEL : LIE_FINISH_LENGTH));
            assert(lie_flow_snapshot(lie_job_flow(jobs[i]), &flow) == LIE_FLOW_OK);
            assert(!flow.in_flight && !flow.device_in_flight && !flow.borrowed);
            assert(flow.published_tokens == (i == 1 ? 2 : 8));
        }
    }
    for (unsigned i = 0; i < USERS; ++i) lie_job_release(jobs[i]);
    lie_core_stop(core);
    if (failures) {
        for (unsigned j = 0; j < 5000 && !retirement(core).blocked; ++j) tick();
        lie_core_retirement_info blocked = retirement(core);
        assert(blocked.blocked && blocked.retained_sequences == 1 && blocked.model_retained);
        assert(victim.drains == failures && !victim.released && victim.pair.pending == 2);
        assert(lie_core_retirement_retry(core, NULL) == LIE_OK);
    }
    wait_core(core, LIE_STOPPED);
    assert(!retirement(core).retained_sequences && !retirement(core).model_retained);
    lie_core_destroy(core);
    assert(!victim.owner && !victim.sequence && victim.released == 1 && victim.drains == failures+1);
}

int main(void) {
    cancel_pair(0);
    cancel_pair(2);
    puts("Host fixture only: cancelled narrow MTP pair, peer delivery and retained drain retry passed");
}
