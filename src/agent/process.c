/* SPDX-License-Identifier: MIT */
#include "process.h"
#include "child.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int64_t monotonic_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static int process(const char *const argv[], const char *cwd, unsigned timeout_ms,
                size_t limit, la_tick tick, void *context, bool owned, int guard_fd, la_process_result *out, la_error *e) {
  memset(out, 0, sizeof(*out)); out->exit_code = -1;
  if (!argv || !argv[0] || !timeout_ms || timeout_ms > 600000 || limit > LA_MESSAGE_LIMIT) {
    la_fail(e, "Invalid child-process limits"); return -1;
  }
  out->output = calloc(limit + 1, 1);
  if (!out->output) { la_fail(e, "Cannot allocate process output"); return -1; }
  int pipe_fd[2];
  if (pipe2(pipe_fd, O_CLOEXEC)) { la_fail(e, "Cannot create process pipe: %s", strerror(errno)); goto fail; }
  pid_t pid;
  if (owned) {
    if (la_child_spawn(argv, cwd, -1, pipe_fd[1], guard_fd, &pid, e)) {
      close(pipe_fd[0]); close(pipe_fd[1]); goto fail;
    }
  } else pid = fork();
  if (pid < 0) { close(pipe_fd[0]); close(pipe_fd[1]); la_fail(e, "Cannot fork process: %s", strerror(errno)); goto fail; }
  if (!pid) {
    if (setpgid(0, 0)) _exit(126);
    signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL); signal(SIGPIPE, SIG_DFL);
    int input = open("/dev/null", O_RDONLY);
    if (input < 0 || dup2(input, STDIN_FILENO) < 0 || dup2(pipe_fd[1], STDOUT_FILENO) < 0 ||
        dup2(pipe_fd[1], STDERR_FILENO) < 0 || (cwd && chdir(cwd))) _exit(126);
    if (input > STDERR_FILENO) close(input);
    close(pipe_fd[0]); close(pipe_fd[1]);
    execvp(argv[0], (char *const *)argv);
    _exit(errno == ENOENT ? 127 : 126);
  }
  close(pipe_fd[1]);
  out->started = true;
  if (!owned) setpgid(pid, pid);
  int flags = fcntl(pipe_fd[0], F_GETFL);
  if (flags >= 0) fcntl(pipe_fd[0], F_SETFL, flags | O_NONBLOCK);
  int64_t start = monotonic_ms(), stopped_at = 0, exited_at = 0;
  bool eof = false, exited = false, internal_error = false;
  for (;;) {
    int64_t now = monotonic_ms();
    if (tick && !tick(context)) out->cancelled = true;
    if (now - start >= timeout_ms) out->timed_out = true;
    /* WNOWAIT pins the child's PID until group cleanup is finished. */
    siginfo_t info = {0};
    if (waitid(P_PID, (id_t)pid, &info, WEXITED | WNOHANG | WNOWAIT)) {
      if (errno != EINTR) { internal_error = true; out->cancelled = true; }
    } else if (info.si_pid == pid && !exited) { exited = true; exited_at = now; }
    if ((out->cancelled || out->timed_out || (exited && !eof && now - exited_at >= 100)) && !stopped_at) {
      kill(-pid, SIGTERM); stopped_at = now;
    }
    if (stopped_at && now - stopped_at >= 300) {
      if (owned) kill(pid, SIGUSR2);
      else kill(-pid, SIGKILL);
    }
    struct pollfd p = {pipe_fd[0], POLLIN, 0};
    int poll_rc = poll(&p, 1, 20);
    if (poll_rc < 0 && errno != EINTR) { internal_error = true; out->cancelled = true; }
    char buf[8192];
    for (unsigned reads = 0; reads < 64; ++reads) {
      ssize_t n = read(pipe_fd[0], buf, sizeof(buf));
      if (n == 0) { eof = true; break; }
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) { internal_error = true; out->cancelled = true; eof = true; }
        break;
      }
      size_t keep = (size_t)n < limit - out->bytes ? (size_t)n : limit - out->bytes;
      memcpy(out->output + out->bytes, buf, keep); out->bytes += keep;
      if (keep != (size_t)n) out->truncated = true;
    }
    if (exited && eof) break;
    if (stopped_at && now - stopped_at > 1500 && exited) {
      out->truncated = true; break;
    }
  }
  close(pipe_fd[0]);
  /* Reap only after the process group has had its bounded shutdown. */
  kill(-pid, SIGKILL);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) { internal_error = true; break; }
  }
  out->output[out->bytes] = 0;
  out->exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 125;
  if (internal_error) { la_fail(e, "Child process observation failed"); return -1; }
  return 0;
fail:
  la_process_free(out); return -1;
}

int la_process(const char *const argv[], const char *cwd, unsigned timeout_ms,
                size_t limit, la_tick tick, void *context, la_process_result *out, la_error *e) {
  return process(argv, cwd, timeout_ms, limit, tick, context, false, -1, out, e);
}
int la_process_owned(const char *const argv[], const char *cwd, unsigned timeout_ms,
                size_t limit, la_tick tick, void *context, int guard_fd, la_process_result *out, la_error *e) {
  return process(argv, cwd, timeout_ms, limit, tick, context, true, guard_fd, out, e);
}

void la_process_free(la_process_result *r) { free(r->output); memset(r, 0, sizeof(*r)); }

int la_workspace_root(const char *override, char out[LA_PATH_LIMIT], la_error *e) {
  char cwd[LA_PATH_LIMIT];
  if (override) {
    if (!realpath(override, out)) { la_fail(e, "Cannot resolve workspace: %s", strerror(errno)); return -1; }
    return 0;
  }
  if (!getcwd(cwd, sizeof(cwd))) { la_fail(e, "Cannot resolve current directory"); return -1; }
  const char *argv[] = {"git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", cwd,
    "rev-parse", "--show-toplevel", NULL};
  la_process_result result;
  if (la_process(argv, cwd, 3000, LA_PATH_LIMIT-1, NULL, NULL, &result, e)) { la_process_free(&result); return -1; }
  int rc = 0;
  if (!result.exit_code && !result.truncated) {
    if (result.bytes && result.output[result.bytes-1] == '\n') result.output[--result.bytes] = 0;
    if (!realpath(result.output, out)) { la_fail(e, "Cannot resolve Git worktree root"); rc = -1; }
  } else strcpy(out, cwd);
  la_process_free(&result);
  return rc;
}
