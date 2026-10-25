/* SPDX-License-Identifier: MIT */
/* Per-job Linux supervisor. Never loads project code or runs an event loop
 * supplied by a plugin. fd 4 retains the writer lease until ECHILD. */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t stop_requested, force_requested;
static void stop(int signal_number) {
  stop_requested = 1;
  if (signal_number == SIGUSR2) force_requested = 1;
}
static int64_t now_ms(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec*1000+t.tv_nsec/1000000;
}
/* Only direct children from this single-threaded supervisor are signalled.
 * None are reaped while parsing, so even exited child PIDs cannot be reused.
 * A full buffer may omit children; repeated passes follow adoption/reaping. */
static int signal_adopted(pid_t primary, bool primary_pinned, int signal_number) {
  char path[96], bytes[65537];
  snprintf(path, sizeof(path), "/proc/self/task/%ld/children", (long)getpid());
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  ssize_t n;
  do { n = read(fd, bytes, sizeof(bytes)-1); } while (n < 0 && errno == EINTR);
  close(fd); if (n < 0) return -1;
  bytes[n] = 0; char *at = bytes;
  while (*at) {
    while (*at == ' ') ++at;
    if (!*at) break;
    char *end; errno = 0; long value = strtol(at, &end, 10);
    if (errno || end == at || value <= 0 || value > INT_MAX || (*end && *end != ' ')) return -1;
    if (!*end && n == (ssize_t)sizeof(bytes)-1) break;
    if (!primary_pinned || value != primary) (void)kill((pid_t)value, signal_number);
    at = end;
  }
  return 0;
}
int main(int argc, char **argv) {
  if (argc < 6 || strcmp(argv[1], "1") || strcmp(argv[4], "--") ||
      (strcmp(argv[3], "4") && strcmp(argv[3], "-"))) return 125;
  char *end; errno = 0; long expected = strtol(argv[2], &end, 10);
  if (errno || *end || expected <= 1 || expected > INT_MAX) return 125;
  bool guarded = !strcmp(argv[3], "4");
  if (guarded && fcntl(4, F_GETFD) < 0) return 125;
  if (!guarded) close(4);
  struct sigaction action = {.sa_handler = stop}; sigemptyset(&action.sa_mask);
  if (sigaction(SIGTERM, &action, NULL) || sigaction(SIGINT, &action, NULL) ||
      sigaction(SIGHUP, &action, NULL) || sigaction(SIGUSR2, &action, NULL) ||
      prctl(PR_SET_CHILD_SUBREAPER, 1L) || prctl(PR_SET_PDEATHSIG, (long)SIGTERM)) return 125;
  /* PDEATHSIG does not report a death which preceded its installation. */
  if (getppid() != (pid_t)expected || stop_requested) return 125;
  pid_t supervisor = getpid(), primary = fork();
  if (primary < 0) return 125;
  if (!primary) {
    const int signals[] = {SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGCHLD, SIGUSR2};
    for (size_t i = 0; i < sizeof(signals)/sizeof(signals[0]); ++i) signal(signals[i], SIG_DFL);
    sigset_t mask; sigemptyset(&mask); sigprocmask(SIG_SETMASK, &mask, NULL);
    if (setpgid(0, 0) || prctl(PR_SET_PDEATHSIG, (long)SIGKILL) || getppid() != supervisor) _exit(125);
    execvp(argv[5], argv+5); _exit(errno == ENOENT ? 127 : 126);
  }
  /* Only the worker owns stdin/stdout and fd 3. An MCP socket held here would
   * hide EOF from both peers. stderr remains available for supervisor and
   * sanitizer diagnostics, separate from the MCP protocol channel. */
  close(0); close(1); close(3); (void)setpgid(primary, primary);
  int status = 0; bool pinned = true, have_status = false;
  int64_t stopping = 0;
  for (;;) {
    if (pinned) {
      siginfo_t info = {0};
      if (!waitid(P_PID, (id_t)primary, &info, WEXITED | WNOHANG | WNOWAIT) && info.si_pid == primary) stop_requested = 1;
    }
    if (stop_requested && !stopping) stopping = now_ms();
    if (stopping) {
      int signal_number = force_requested || now_ms()-stopping >= 300 ? SIGKILL : SIGTERM;
      /* Only signal a process group while its unreaped leader reserves the ID.
       * After reaping, orphan groups are handled through owned direct children. */
      if (pinned) {
        (void)kill(-primary, signal_number);
        /* A trusted primary can move itself into another existing group.
         * Its unreaped PID remains owned even when its initial group is empty. */
        (void)kill(primary, signal_number);
      }
      if (signal_adopted(primary, pinned, signal_number)) {
        /* An unreadable ownership inventory cannot prove retirement. */
        force_requested = 1;
      }
      if (pinned) {
        pid_t got = waitpid(primary, &status, WNOHANG);
        if (got == primary) { pinned = false; have_status = true; }
      }
      if (!pinned) {
        int ignored; pid_t got;
        do { got = waitpid(-1, &ignored, WNOHANG); } while (got > 0 || (got < 0 && errno == EINTR));
        if (got < 0 && errno == ECHILD) break;
      }
    }
    struct timespec delay = {0, 10000000}; (void)nanosleep(&delay, NULL);
  }
  if (!have_status) return 125;
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) {
    int number = WTERMSIG(status); signal(number, SIG_DFL); raise(number);
    return 128+number;
  }
  return 125;
}
