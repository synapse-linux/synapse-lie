/* SPDX-License-Identifier: MIT */
/* Synthetic core restart/reactive/cancellation checks. NOT-INFERENCE. */
#include "lie/core.h"
#include "fake_executor.h"
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define TEST_CACHE_BYTES (UINT64_C(16) * 1024u * 1024u)

static atomic_bool held,entered,read_fault;
static atomic_uint read_faults;
#ifdef TEST_MTP_CACHE
static const char *test_predictor=":fixture:";
static unsigned test_drafts;
#endif
static void pause_short(void){struct timespec t={0,1000000};nanosleep(&t,NULL);}
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *out,size_t bytes,off_t offset){
    if(atomic_load(&held)){atomic_store(&entered,true);while(atomic_load(&held))pause_short();}
    if(atomic_load(&read_fault)){atomic_fetch_add(&read_faults,1);errno=EIO;return -1;}
    return __real_pread(fd,out,bytes,offset);
}
static void wait_read(void){for(unsigned i=0;i<4000;++i){if(atomic_load(&entered))return;pause_short();}assert(!"read barrier deadline");}
static lie_core_info wait_state(lie_core *c,lie_core_state target){
    lie_core_info i;
    for(unsigned n=0;n<5000;++n){lie_core_snapshot(c,&i);if(i.state==target)return i;pause_short();}
    assert(!"core state deadline");return i;
}
static lie_core *start_width(const char *path,uint64_t ram,unsigned width){
    lie_core_options o;lie_core_options_init(&o);o.cache_policy.enabled=false;o.model_path=":fixture:";o.context=128;o.chunk=4;o.max_active=width;
#ifdef TEST_MTP_CACHE
    o.mtp_model_path=test_predictor;o.mtp_draft_tokens=test_drafts;
#endif
    o.prefix_cache_bytes=ram;if(path)o.ssd=(lie_store_options){path,1024*1024,65536};
    lie_core *c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);return c;
}
static lie_core *start(const char *path,uint64_t ram){return start_width(path,ram,2);}
static lie_core_info stop(lie_core *c){lie_core_stop(c);lie_core_info i=wait_state(c,LIE_STOPPED);assert(!i.ssd.pending&&!i.ssd.staging_bytes);lie_core_destroy(c);return i;}
static lie_job *submit(lie_core *c,const int32_t *tokens,size_t n,unsigned output){
    lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;r.tokens=tokens;r.token_count=n;r.max_tokens=output;
    lie_job *j=NULL;assert(!lie_core_submit(c,&r,&j)&&j);return j;
}
static lie_job_info consume(lie_job *j,lie_flow_end end){
    bool finished=false;unsigned count=0;
    for(unsigned n=0;n<8000;++n){lie_flow_event e;lie_flow_status rc=lie_flow_next(lie_job_flow(j),&e);
        if(rc==LIE_FLOW_WOULD_BLOCK){struct pollfd fd={lie_flow_fd(lie_job_flow(j),LIE_FLOW_OUTPUT_READY),POLLIN,0};
            assert(poll(&fd,1,1)>=0);assert(lie_flow_drain(lie_job_flow(j),LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);continue;}
        assert(rc==LIE_FLOW_OK);if(e.end!=LIE_FLOW_ACTIVE){assert(e.end==end);finished=true;break;}
        count+=(unsigned)e.tokens;assert(lie_flow_release(lie_job_flow(j),e.ticket)==LIE_FLOW_OK);(void)lie_flow_request(lie_job_flow(j),e.tokens);
    }
    assert(finished);lie_job_info info;lie_job_snapshot(j,&info);
    if(end==LIE_FLOW_COMPLETE){assert(info.output_tokens==count&&info.prefill_tokens+info.cached_tokens==info.prompt_tokens);
        int32_t tokens[32];size_t used=0;assert(lie_job_output_tokens(j,tokens,32,&used)==LIE_OK&&used==count);}
    lie_job_release(j);return info;
}
static void throughput(lie_core *c,uint64_t cached,uint64_t prefill,uint64_t decode){
    lie_throughput_info t;lie_throughput_info_init(&t);
    assert(lie_core_throughput_snapshot(c,&t,NULL)==LIE_OK);
    assert(t.cache_count_valid&&t.cached_tokens==cached&&t.prefill.tokens==prefill&&t.decode.tokens==decode);
    assert(t.prefill.valid&&t.decode.valid);
    if(!prefill)assert(!t.prefill.calls&&!t.prefill.duration_ns);
}
static void read_error_uses_cold_prefill(const char *path,const int32_t *tokens){
    fake_calls_reset();
    lie_core *core=start(path,0);
    assert(lie_core_set_schedule_mode(core,LIE_SCHEDULE_COLD_EXCLUSIVE,NULL)==LIE_OK);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    atomic_store(&read_faults,0);
    atomic_store(&read_fault,true);
    lie_job_info info=consume(submit(core,tokens,8,2),LIE_FLOW_COMPLETE);
    atomic_store(&read_fault,false);
    assert(atomic_load(&read_faults)>0);
    assert(info.ssd_read_ns&&!info.cached_tokens&&!info.ssd_cached_tokens&&info.prefill_tokens==8);
    fake_calls calls=fake_calls_snapshot();
    assert(!calls.restore&&calls.prefill==2);
    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t cold=0;
    unsigned chunks=0,releases=0;
    while(lie_core_trace_next(core,&event)==1){
        assert(event.kind!=LIE_TRACE_PREFILL_REUSED);
        if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!cold);cold=event.jobs[0];
        }else if(event.kind==LIE_TRACE_PREFILL_END){
            assert(cold==event.jobs[0]&&event.status==LIE_OK);
            assert(event.positions[0]==4*(++chunks));
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(cold==event.jobs[0]&&chunks==2&&event.status==LIE_OK);
            ++releases;
        }else if(event.kind==LIE_TRACE_DECODE_BEGIN){
            assert(releases==1);
        }
    }
    assert(cold&&chunks==2&&releases==1);
    lie_core_info state=stop(core);
    assert(state.ssd.misses==1&&!state.ssd.hits&&!state.failed_requests);
}
static void child(const char *self,const char *mode,const char *path){
    pid_t pid=fork();assert(pid>=0);if(!pid){execl(self,self,mode,path,(char *)NULL);_exit(127);}
    int status=0;assert(waitpid(pid,&status,0)==pid&&WIFEXITED(status)&&WEXITSTATUS(status)==0);
}
static void clean(const char *path){
    DIR *d=opendir(path);assert(d);struct dirent *entry;
    while((entry=readdir(d)))if(strcmp(entry->d_name,".")&&strcmp(entry->d_name,".."))assert(!unlinkat(dirfd(d),entry->d_name,0));
    closedir(d);assert(!rmdir(path));
}
/* Hold the first SSD read until all slots have been admitted. A successful
 * partial restore still has a serial suffix. A read error must acquire a
 * cold turn before any computation. A mutating upload failure has its own
 * fatal test below. Each cohort owns a fresh store and distinct prefixes. */
static void delayed_ssd_at_capacity(const char *path, bool fail_reads) {
    enum { PARTIAL = 0, FULL = 1, USERS = LIE_SCHEDULER_ROWS };
    int32_t tokens[USERS][16] = {0};
    unsigned length[USERS], cached[USERS];
    for (unsigned i = 0; i < USERS; ++i) {
        /* KVC names include rendered text. The fixture maps IDs 10..17
         * to the same byte, so use its literal byte vocabulary. */
        tokens[i][1] = 128 + 'A' + (int32_t)i;
        length[i] = i == PARTIAL ? 16 : i == FULL ? 4 : 8;
        cached[i] = !fail_reads && (i == PARTIAL || i == FULL) ? 4 : 0;
    }

    lie_core *seed = start_width(path, 0, USERS);
    for (unsigned i = 0; i < 2; ++i)
        consume(submit(seed, tokens[i], 4, 1), LIE_FLOW_COMPLETE);
    assert(stop(seed).ssd.writes == 2);

    lie_core *core = start_width(path, 0, USERS);
    lie_schedule_info info;
    lie_schedule_info_init(&info);
    assert(lie_core_schedule_snapshot(core, &info, NULL) == LIE_OK);
    assert(info.mode == LIE_SCHEDULE_COLD_EXCLUSIVE);
    assert(lie_core_trace_enable(core, true, NULL) == LIE_OK);
    atomic_store(&read_faults, 0);
    atomic_store(&entered, false);
    atomic_store(&held, true);
    lie_job *jobs[USERS];
    jobs[0] = submit(core, tokens[0], length[0], 1);
    wait_read();
    /* Cold misses can otherwise finish before the eighth submission. */
    fake_barrier_arm_phase(FAKE_PREFILL);
    for (unsigned i = 1; i < USERS; ++i)
        jobs[i] = submit(core, tokens[i], length[i], 1);
    lie_core_info loaded;
    lie_core_snapshot(core, &loaded);
    assert(loaded.active + loaded.queued == USERS && loaded.ssd.pending);
    atomic_store(&read_fault, fail_reads);
    atomic_store(&held, false);
    fake_barrier_release();
    for (unsigned i = 0; i < USERS; ++i) {
        lie_job_info job = consume(jobs[i], LIE_FLOW_COMPLETE);
        assert(job.output_tokens == 1 && job.ssd_cached_tokens == cached[i]);
        assert(job.cached_tokens == cached[i] && job.prefill_tokens == length[i] - cached[i]);
    }
    atomic_store(&read_fault, false);
    assert((atomic_load(&read_faults) > 0) == fail_reads);
    throughput(core, fail_reads ? 0 : 8, fail_reads ? 68 : 60, USERS);

    uint64_t ids[USERS] = {0}, owner = 0, cold = 0, pending = 0;
    unsigned admitted = 0, position[USERS] = {0}, grants[USERS] = {0}, hits[USERS] = {0};
    lie_schedule_event e;
    lie_schedule_event_init(&e);
    while (lie_core_trace_next(core, &e) == 1) {
        if (e.kind == LIE_TRACE_ADMITTED) {
            assert(admitted < USERS);
            ids[admitted++] = e.jobs[0];
            continue;
        }
        if (e.kind == LIE_TRACE_DECODE_BEGIN || e.kind == LIE_TRACE_DECODE_END) {
            assert(!cold && !pending);
            for (unsigned row = 0; row < e.rows; ++row)
                assert(e.jobs[row] != owner);
            continue;
        }
        unsigned i = 0;
        while (i < admitted && ids[i] != e.jobs[0]) ++i;
        assert(i < admitted);
        switch (e.kind) {
        case LIE_TRACE_PREFILL_REUSED:
            assert(cached[i] && !position[i] && e.tokens[0] == cached[i]);
            position[i] = cached[i];
            ++hits[i];
            break;
        case LIE_TRACE_COLD_PREFILL_ACQUIRED:
            assert(!owner && !cold && !cached[i] && !position[i]);
            cold = owner = ids[i];
            ++grants[i];
            break;
        case LIE_TRACE_PREFILL_BEGIN:
            if (!owner) {
                assert(cached[i] && hits[i] && !cold);
                owner = ids[i];
            }
            assert(!pending && owner == ids[i] && e.positions[0] == position[i]);
            assert(e.tokens[0] == 4 && position[i] < length[i]);
            pending = ids[i];
            break;
        case LIE_TRACE_PREFILL_END:
            assert(pending == ids[i] && owner == ids[i] && e.status == LIE_OK);
            assert(e.tokens[0] == 4 && e.positions[0] == position[i] + 4);
            pending = 0;
            position[i] += 4;
            if (!cold && position[i] == length[i]) owner = 0;
            break;
        case LIE_TRACE_COLD_PREFILL_RELEASED:
            assert(!pending && cold == ids[i] && owner == ids[i] && position[i] == length[i]);
            cold = owner = 0;
            break;
        default:
            break;
        }
    }
    assert(admitted == USERS && !pending && !owner && !cold);
    assert(lie_core_schedule_snapshot(core, &info, NULL) == LIE_OK && !info.trace_dropped);
    for (unsigned i = 0; i < USERS; ++i) {
        assert(position[i] == length[i]);
        assert(hits[i] == (cached[i] != 0) && grants[i] == (cached[i] == 0));
    }
    lie_core_info state = stop(core);
    assert(!state.failed_requests && state.ssd.hits == (fail_reads ? 0u : 2u));
    clean(path);
}

int main(int argc,char **argv){
    int32_t a[]={0,10,10,10,20,20,20,20},b[]={1,30,30,30};lie_job_info i;
    if(argc==3){
#ifdef TEST_MTP_CACHE
        if(!strcmp(argv[1],"different-predictor"))test_predictor=":wide-fixture:";
        if(!strcmp(argv[1],"different-drafts"))test_drafts=2;
#endif
        lie_core *c=start(argv[2],0);i=consume(submit(c,a,4,8),LIE_FLOW_COMPLETE);
        bool restore=!strcmp(argv[1],"restore");assert(i.ssd_cached_tokens==(restore?4u:0u)&&i.prefill_tokens==(restore?0u:4u));
        throughput(c,restore?4:0,restore?0:4,8);
        lie_core_info ci=stop(c);assert(restore?ci.ssd.hits==1:ci.ssd.writes==1);return 0;
    }
    assert(argc==1);char cwd[2048],base[2200],path[2300];assert(getcwd(cwd,sizeof(cwd)));
    snprintf(base,sizeof(base),"%s/ssd-core-XXXXXX",cwd);assert(mkdtemp(base));snprintf(path,sizeof(path),"%s/store",base);
    delayed_ssd_at_capacity(path, false);
    delayed_ssd_at_capacity(path, true);
    child(argv[0],"seed",path);child(argv[0],"restore",path); /* Real process exit/restart. */
#ifdef TEST_MTP_CACHE
    /* Same text/tokens must miss before upload when predictor weights/config
     * change. Each child opens a new live model domain and rebuilds the index. */
    child(argv[0],"different-predictor",path);child(argv[0],"seed",path);
    child(argv[0],"different-drafts",path);child(argv[0],"seed",path);
    child(argv[0],"restore",path);
#endif
    fake_calls_reset();lie_core *c=start(path,0);
    i=consume(submit(c,a,8,8),LIE_FLOW_COMPLETE);assert(i.ssd_cached_tokens==4&&i.prefill_tokens==4&&i.ssd_read_ns&&i.cache_restore_ns);
    throughput(c,4,4,8);
    lie_core_info ci=stop(c);assert(ci.ssd.writes==1&&!ci.cache.entries&&fake_calls_snapshot().restore==1);
    c=start(path,TEST_CACHE_BYTES);
    i=consume(submit(c,a,8,8),LIE_FLOW_COMPLETE);assert(i.ssd_cached_tokens==8&&!i.prefill_tokens);
    i=consume(submit(c,a,8,8),LIE_FLOW_COMPLETE);assert(!i.ssd_cached_tokens&&i.cached_tokens==8);
    throughput(c,16,0,16);stop(c);
    /* Disabled SSD never reads the existing store, even with matching tokens. */
    c=start(NULL,TEST_CACHE_BYTES);i=consume(submit(c,a,4,8),LIE_FLOW_COMPLETE);assert(!i.cached_tokens);stop(c);

    /* A disk read cannot stall an already runnable inference row. Give B eight
     * more credits while A's I/O thread is deliberately blocked in pread. */
    c=start(path,TEST_CACHE_BYTES);lie_job *peer=submit(c,b,4,16);
    for(unsigned n=0;n<4000;++n){lie_core_snapshot(c,&ci);if(ci.output_blocked&&!ci.ssd.pending)break;pause_short();}
    assert(ci.output_blocked==1&&!ci.ssd.pending);
    atomic_store(&entered,false);atomic_store(&held,true);lie_job *pending=submit(c,a,8,8);wait_read();
    i=consume(peer,LIE_FLOW_COMPLETE);assert(i.output_tokens==16); /* Still held: pure inference progressed. */
    lie_job_cancel(pending);consume(pending,LIE_FLOW_CANCELLED);
    atomic_store(&held,false);stop(c);

    if(LIE_DS4_CACHE_POLICY){
        /* min_tokens=0 must still skip an empty live sequence when graceful
         * stop races its first SSD read. No empty backend capture is valid. */
        lie_core_options o;lie_core_options_init(&o);o.model_path=":fixture:";o.context=128;o.chunk=4;o.max_active=2;
#ifdef TEST_MTP_CACHE
        o.mtp_model_path=test_predictor;o.mtp_draft_tokens=test_drafts;
#endif
        o.prefix_cache_bytes=0;o.ssd=(lie_store_options){path,1024*1024,65536};o.cache_policy.min_tokens=0;
        fake_calls_reset();c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);
        atomic_store(&entered,false);atomic_store(&held,true);pending=submit(c,a,8,8);wait_read();
        lie_core_stop(c);atomic_store(&held,false);consume(pending,LIE_FLOW_CANCELLED);
        ci=stop(c);assert(!ci.failed_requests&&!ci.error[0]&&!fake_calls_snapshot().capture);

        o.ssd=(lie_store_options){0};o.prefix_cache_bytes=TEST_CACHE_BYTES;
        fake_calls_reset();c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);
        fake_barrier_arm_phase(FAKE_DECODE);pending=submit(c,a,8,1);fake_barrier_wait();
        fake_state_fault(2);fake_barrier_release();i=consume(pending,LIE_FLOW_ERROR);
        assert(i.error[0]&&i.finish==LIE_FINISH_BACKEND);ci=stop(c);assert(ci.failed_requests==1);
        fake_calls_reset();
    }

    read_error_uses_cold_prefill(path,a);

    /* A mutating upload failure poisons the core; it cannot turn into prefill. */
    fake_calls_reset();c=start(path,0);fake_state_fault(3);
    consume(submit(c,a,8,8),LIE_FLOW_ERROR);wait_state(c,LIE_FAILED);
    fake_calls calls=fake_calls_snapshot();assert(calls.restore==1&&!calls.prefill&&!calls.decode);stop(c);fake_calls_reset();
    clean(path);assert(!rmdir(base));
    puts("Shared core SSD process restart, RAM promotion, reactive progress and cancellation: PASS (NOT-INFERENCE)");return 0;
}
