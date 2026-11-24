/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "diagnostics.h"
#include <errno.h>
#include <poll.h>
#include <stdlib.h>
#include <unistd.h>

static void drain_fd(int fd) {
  uint64_t value;
  ssize_t n;
  do { n = read(fd, &value, sizeof(value)); } while (n < 0 && errno == EINTR);
  if (n != (ssize_t)sizeof(value) && !(n < 0 && errno == EAGAIN)) abort();
}

/* The sole owner waits on its existing wake, retained I/O and job flow FDs.
 * The snapshot preserves the live per-slot traversal and poll accounting. */
bool lie_core_owner_wait(lie_core *w, bool profile, uint64_t profile_revision) {
  struct pollfd fds[LIE_CORE_JOBS + 5];
  size_t count = 1;
  fds[0] = (struct pollfd){w->wake, POLLIN, 0};
  if (w->store)
    fds[count++] = (struct pollfd){lie_store_fd(w->store), POLLIN, 0};
  if (w->preparation.progress && w->preparation_outstanding)
    fds[count++] = (struct pollfd){w->preparation.ready_fd, POLLIN, 0};
  int execution_io=lie_core_execution_io_fd(w->execution);
  int execution_device=lie_core_execution_device_fd(w->execution);
  int extra[2]={execution_io,execution_device};
  for(unsigned i=0;i<2;++i)if(extra[i]>=0) {
    bool duplicate=false;for(size_t j=0;j<count;++j)duplicate|=fds[j].fd==extra[i];
    if(!duplicate)fds[count++]=(struct pollfd){extra[i],POLLIN,0};
  }
  pthread_mutex_lock(&w->gate);
  bool poll_active = w->info.active || w->info.queued;
  for (size_t i = 0; i < LIE_CORE_JOBS; ++i)
    if (w->jobs[i])
      fds[count++] = (struct pollfd){lie_flow_fd(w->jobs[i]->flow,
                                                LIE_FLOW_WORK_READY), POLLIN, 0};
  pthread_mutex_unlock(&w->gate);

  uint64_t poll_start = 0, poll_end = 0;
  bool poll_clock = profile && lie_worker_clock_ns(&poll_start);
  int result;
  do { result = poll(fds, count, -1); } while (result < 0 && errno == EINTR);
  if (profile) {
    bool valid = lie_worker_clock_ns(&poll_end) && poll_clock &&
                 poll_end >= poll_start;
    pthread_mutex_lock(&w->gate);
    if (w->diagnostics.enabled && profile_revision == w->diagnostics_revision) {
      if (valid)
        lie_diagnostics_add(&w->diagnostics,
            poll_active ? &w->diagnostics.poll_active_ns
                        : &w->diagnostics.poll_idle_ns,
            poll_end - poll_start);
      else
        w->diagnostics.valid = false;
    }
    pthread_mutex_unlock(&w->gate);
  }
  if (result < 0) abort();
  bool preparation_ready = false;
  for (size_t i = 0; i < count; ++i) {
    bool execution=fds[i].fd==execution_io || fds[i].fd==execution_device;
    if(execution && (fds[i].revents&(POLLERR|POLLHUP|POLLNVAL))) {
      lie_error error={0};
      (void)lie_core_execution_readiness_failed(w->execution,fds[i].fd,&error);
      if(w->preparation.ready_fd==fds[i].fd)w->preparation.ready_fd=-1;
      lie_worker_poison(w,&error);continue;
    }
    if (fds[i].revents & POLLIN) {
      if (w->preparation.progress &&
          fds[i].fd == w->preparation.ready_fd)
        preparation_ready = true; /* The provider drains its own FD. */
      else if (!execution && fds[i].fd != lie_store_fd(w->store))
        drain_fd(fds[i].fd);
    }
  }
  return preparation_ready;
}

void lie_core_drain(lie_core *w) { drain_fd(w->notice); }
