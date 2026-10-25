/* SPDX-License-Identifier: MIT */
#include "child.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

extern char **environ;
static int spawn_io(const char *const argv[], const char *cwd, int input_fd, int output_fd,
                      int error_fd, int protocol_fd, int guard_fd, pid_t *pid, la_error *e) {
  if (!argv || !argv[0] || !pid || output_fd < 0 || error_fd < 0) { la_fail(e, "Invalid owned child admission"); return -1; }
  char executable[LA_PATH_LIMIT], parent[32];
  ssize_t n = readlink("/proc/self/exe", executable, sizeof(executable)-1);
  if (n <= 0 || (size_t)n >= sizeof(executable)-1) { la_fail(e, "Cannot locate owned child supervisor"); return -1; }
  executable[n] = 0; char *slash = strrchr(executable, '/');
  const char suffix[] = "/lie-agent-child";
  if (!slash || (size_t)(slash-executable)+sizeof(suffix) > sizeof(executable)) {
    la_fail(e, "Cannot locate owned child supervisor"); return -1;
  }
  memcpy(slash, suffix, sizeof(suffix));
  if (access(executable, X_OK)) { la_fail(e, "Owned child supervisor is missing or not executable: %s", executable); return -1; }
  snprintf(parent, sizeof(parent), "%ld", (long)getpid());
  const char *args[262] = {executable, "1", parent, guard_fd >= 0 ? "4" : "-", "--"};
  size_t count = 0;
  while (argv[count]) {
    if (count == 256) { la_fail(e, "Owned child argument limit exceeded"); return -1; }
    args[5+count] = argv[count]; ++count;
  }
  args[5+count] = NULL;
  int copies[5] = {-1, -1, -1, -1, -1}, sources[] = {input_fd, output_fd, error_fd, protocol_fd, guard_fd};
  int rc = 0; bool actions_live = false, attributes_live = false;
  posix_spawn_file_actions_t actions; posix_spawnattr_t attributes;
  /* Distinct descriptors above 4 make mapping independent of caller fd layout.
   * closefrom also prevents leaking SQLite, sockets or device handles. */
  for (size_t i = 0; i < 5; ++i) if (sources[i] >= 0) {
    copies[i] = fcntl(sources[i], F_DUPFD_CLOEXEC, 5);
    if (copies[i] < 0) { rc = errno; goto done; }
  }
#define SETUP(call) do { if ((rc = (call))) goto done; } while (0)
  SETUP(posix_spawn_file_actions_init(&actions)); actions_live = true;
  SETUP(posix_spawnattr_init(&attributes)); attributes_live = true;
  for (int fd = 0; fd < 5; ++fd) {
    if (copies[fd] >= 0) SETUP(posix_spawn_file_actions_adddup2(&actions, copies[fd], fd));
    else if (!fd) SETUP(posix_spawn_file_actions_addopen(&actions, fd, "/dev/null", O_RDONLY, 0));
    else SETUP(posix_spawn_file_actions_addclose(&actions, fd));
  }
  SETUP(posix_spawn_file_actions_addclosefrom_np(&actions, 5));
  if (cwd) SETUP(posix_spawn_file_actions_addchdir_np(&actions, cwd));
  sigset_t defaults, mask; sigemptyset(&defaults); sigemptyset(&mask);
  const int signals[] = {SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGCHLD, SIGUSR2};
  for (size_t i = 0; i < sizeof(signals)/sizeof(signals[0]); ++i) sigaddset(&defaults, signals[i]);
  SETUP(posix_spawnattr_setsigdefault(&attributes, &defaults));
  SETUP(posix_spawnattr_setsigmask(&attributes, &mask));
  SETUP(posix_spawnattr_setpgroup(&attributes, 0));
  SETUP(posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK));
  SETUP(posix_spawn(pid, executable, &actions, &attributes, (char *const *)args, environ));
#undef SETUP
done:
  if (actions_live) posix_spawn_file_actions_destroy(&actions);
  if (attributes_live) posix_spawnattr_destroy(&attributes);
  for (size_t i = 0; i < 5; ++i) if (copies[i] >= 0) close(copies[i]);
  if (rc) { la_fail(e, "Cannot spawn owned child supervisor: %s", strerror(rc)); return -1; }
  return 0;
}
int la_child_spawn(const char *const argv[], const char *cwd, int protocol_fd,
                   int output_fd, int guard_fd, pid_t *pid, la_error *e) {
  return spawn_io(argv, cwd, -1, output_fd, output_fd, protocol_fd, guard_fd, pid, e);
}
int la_child_spawn_stdio(const char *const argv[], const char *cwd, int duplex_fd,
                         int diagnostics_fd, int guard_fd, pid_t *pid, la_error *e) {
  if (duplex_fd < 0) { la_fail(e, "Missing owned stdio channel"); return -1; }
  return spawn_io(argv, cwd, duplex_fd, duplex_fd, diagnostics_fd, -1, guard_fd, pid, e);
}
