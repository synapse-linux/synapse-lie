/* SPDX-License-Identifier: MIT */
#include "tmux.h"
#include "control.h"
#include "process.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static int command(const char *const argv[], la_process_result *r, la_error *e) {
  if (la_process(argv, NULL, 5000, 2048, NULL, NULL, r, e)) return -1;
  if (r->exit_code || r->truncated || r->timed_out) {
    la_fail(e, "tmux command failed (exit %d)", r->exit_code); return -1;
  }
  return 0;
}

static bool pane_valid(const char *s) {
  if (!s || *s++ != '%' || !*s || strlen(s) > 20) return false;
  for (; *s; ++s) if (*s < '0' || *s > '9') return false;
  return true;
}

int la_tmux_init(la_tmux *t, const char *root, la_error *e) {
  memset(t, 0, sizeof(*t));
  const char *configured = getenv("LIE_AGENT_TMUX");
  if (!configured || !*configured) configured = "tmux";
  if (strlen(configured) >= sizeof(t->binary)) { la_fail(e, "tmux executable path is too long"); return -1; }
  strcpy(t->binary, configured);
  char path[108];
  if (la_control_path(root, "00000000000000000000000000000000", path, e)) return -1;
  char *suffix = strrchr(path, '-');
  if (!suffix) { la_fail(e, "Cannot determine tmux socket namespace"); return -1; }
  strcpy(suffix, "-tmux.sock"); strcpy(t->socket, path);
  ssize_t n = readlink("/proc/self/exe", t->executable, sizeof(t->executable)-1);
  if (n < 0 || (size_t)n >= sizeof(t->executable)-1) { la_fail(e, "Cannot locate lie-agent executable"); return -1; }
  t->executable[n] = 0;
  if (la_join(t->config, root, "tmux-v2.conf", e)) return -1;
  const char *version[] = {t->binary, "-V", NULL};
  la_process_result result;
  int rc = command(version, &result, e);
  unsigned major = 0, minor = 0;
  if (!rc && (sscanf(result.output, "tmux %u.%u", &major, &minor) != 2 || major < 3 || (major == 3 && minor < 2))) rc = -1;
  la_process_free(&result);
  if (rc) { la_fail(e, "tmux 3.2 or newer is required; set LIE_AGENT_TMUX to its executable if needed"); return -1; }
  int fd = la_private_file(t->config, e);
  if (fd < 0) return -1;
  struct stat st;
  if (flock(fd, LOCK_EX) || fstat(fd, &st)) { close(fd); la_fail(e, "Cannot inspect tmux configuration"); return -1; }
  static const char config[] =
    "# lie-agent private tmux configuration v2\n"
    "set-option -s exit-unattached off\n"
    "set-option -g destroy-unattached off\n"
    "set-option -g remain-on-exit on\n"
    "set-option -g history-limit 10000\n"
    "set-option -g status-right 'lie-agent #{session_name}'\n"
    "set-hook -gu client-attached\n"
    "bind-key '(' { switch-client -p ; if-shell -F '#{S:#{?#{&&:#{==:#{session_name},#{client_session}},#{>:#{session_attached},1}},1,}}' { refresh-client -f read-only,ignore-size } }\n"
    "bind-key ')' { switch-client -n ; if-shell -F '#{S:#{?#{&&:#{==:#{session_name},#{client_session}},#{>:#{session_attached},1}},1,}}' { refresh-client -f read-only,ignore-size } }\n"
    "bind-key L { switch-client -l ; if-shell -F '#{S:#{?#{&&:#{==:#{session_name},#{client_session}},#{>:#{session_attached},1}},1,}}' { refresh-client -f read-only,ignore-size } }\n"
    "bind-key s choose-tree -Zs \"attach-session -r -t '%%' ; if-shell -F '#{&&:#{==:#{session_attached},1},#{client_readonly}}' 'switch-client -r'\"\n"
    "bind-key w choose-tree -Zw \"attach-session -r -t '%%' ; if-shell -F '#{&&:#{==:#{session_attached},1},#{client_readonly}}' 'switch-client -r'\"\n"
    "bind-key -n MouseDown1Status { switch-client -t= ; if-shell -F '#{S:#{?#{&&:#{==:#{session_name},#{client_session}},#{>:#{session_attached},1}},1,}}' { refresh-client -f read-only,ignore-size } }\n";
  if (!st.st_size) {
    size_t used = 0;
    while (used < sizeof(config)-1) {
      ssize_t written = write(fd, config+used, sizeof(config)-1-used);
      if (written < 0 && errno == EINTR) continue;
      if (written <= 0) { close(fd); la_fail(e, "Cannot write tmux configuration"); return -1; }
      used += (size_t)written;
    }
    if (fsync(fd)) { close(fd); la_fail(e, "Cannot persist tmux configuration"); return -1; }
  }
  close(fd); return 0;
}

int la_tmux_start(la_tmux *t, const char *root, const char *id, const char *cwd,
                   const char *old_pane, la_error *e) {
  if (!la_valid_id(id)) { la_fail(e, "Invalid session ID"); return -1; }
  char name[64]; snprintf(name, sizeof(name), "lie_%s", id);
  if (old_pane && !pane_valid(old_pane)) { la_fail(e, "Invalid saved terminal identity"); return -1; }
  la_process_result r;
  if (old_pane) {
    const char *inspect[] = {t->binary, "-S", t->socket, "display-message", "-p", "-t", old_pane, "#{pane_dead}", NULL};
    int rc = command(inspect, &r, e);
    bool dead = !rc && !strcmp(r.output, "1\n");
    la_process_free(&r);
    if (dead) {
      const char *respawn[] = {t->binary, "-S", t->socket, "respawn-pane", "-t", old_pane, "-c", cwd,
        t->executable, "_serve", "--state-dir", root, "--session", id, NULL};
      rc = command(respawn, &r, e); la_process_free(&r); return rc;
    }
    if (!rc) { la_fail(e, "The saved tmux pane still has a live process"); return -1; }
    /* A missing tmux server is different from a dead retained pane. Creation
     * below is atomic in tmux and refuses an already existing session. */
  }
  const char *create[] = {t->binary, "-S", t->socket, "-f", t->config, "new-session", "-d", "-s", name, "-c", cwd,
    t->executable, "_serve", "--state-dir", root, "--session", id, NULL};
  int rc = command(create, &r, e); la_process_free(&r); return rc;
}

int la_tmux_clients(la_tmux *t, const char *id) {
  if (!la_valid_id(id)) return -1;
  char name[64]; snprintf(name, sizeof(name), "lie_%s", id);
  const char *argv[] = {t->binary, "-S", t->socket, "display-message", "-p", "-t", name, "#{session_attached}", NULL};
  la_process_result r; la_error ignored = {{0}};
  int rc = command(argv, &r, &ignored);
  char *end = NULL;
  long count = rc ? -1 : strtol(r.output, &end, 10);
  if (count < 0 || count > 1024 || !end || strcmp(end, "\n")) count = -1;
  la_process_free(&r); return (int)count;
}

int la_tmux_remove(la_tmux *t, const char *id, const char *pane, bool apply, la_error *e) {
  if (!la_valid_id(id) || !pane_valid(pane)) { la_fail(e, "Invalid managed terminal identity for removal"); return -1; }
  struct stat st;
  if (lstat(t->socket, &st)) {
    if (errno == ENOENT) return 0;
    la_fail(e, "Cannot inspect managed tmux socket"); return -1;
  }
  if (!S_ISSOCK(st.st_mode) || st.st_uid != getuid()) { la_fail(e, "Managed tmux socket ownership is unverified"); return -1; }
  char name[64], target[66]; snprintf(name, sizeof(name), "lie_%s", id); snprintf(target, sizeof(target), "=%s", name);
  const char *list[] = {t->binary, "-S", t->socket, "list-sessions", "-F", "#{session_name}", NULL};
  la_process_result result;
  int rc = la_process(list, NULL, 5000, 65536, NULL, NULL, &result, e);
  if (rc || result.exit_code || result.truncated || result.timed_out) {
    la_process_free(&result); la_fail(e, "Cannot verify managed terminal absence before removal"); return -1;
  }
  bool exists = false; char *save = NULL;
  for (char *line = strtok_r(result.output, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) if (!strcmp(line, name)) exists = true;
  la_process_free(&result); if (!exists) return 0;
  if (!apply) {
    const char *inspect[] = {t->binary, "-S", t->socket, "display-message", "-p", "-t", pane,
      "#{session_name}|#{pane_id}|#{pane_dead}|#{session_windows}|#{window_panes}", NULL};
    rc = command(inspect, &result, e);
    char expected[128]; snprintf(expected, sizeof(expected), "%s|%s|1|1|1\n", name, pane);
    bool safe = !rc && !strcmp(result.output, expected); la_process_free(&result);
    if (!safe) { la_fail(e, "Managed terminal is live, changed or has additional panes/windows; no terminal was removed"); return -1; }
    return 0;
  }
  /* The server tests identity/death and removes in one synchronous command
   * queue. A client cannot be killed by a stale earlier pane_dead snapshot. */
  char condition[512], remove[96];
  snprintf(condition, sizeof(condition),
    "#{&&:#{==:#{session_name},%s},#{&&:#{==:#{pane_id},%s},#{&&:#{pane_dead},#{&&:#{==:#{session_windows},1},#{==:#{window_panes},1}}}}}", name, pane);
  snprintf(remove, sizeof(remove), "kill-session -t %s", target);
  const char *args[] = {t->binary, "-S", t->socket, "if-shell", "-F", "-t", pane, condition,
    remove, "display-message -p LIE_AGENT_REMOVAL_REFUSED", NULL};
  rc = command(args, &result, e);
  bool safe = !rc && !result.bytes; la_process_free(&result);
  if (!safe) { la_fail(e, "Managed terminal changed before removal; no live process was terminated"); return -1; }
  return 0;
}

static bool input_client_name(const char *name) {
  if (!strcmp(name, "/dev/console")) return true;
  if (!strncmp(name, "/dev/pts/", 9)) name += 9;
  else if (!strncmp(name, "/dev/tty", 8)) name += 8;
  else return false;
  return *name && strlen(name) <= 20 && strspn(name, "0123456789") == strlen(name);
}

static int managed_switch(la_tmux *t, const char *name, bool take_control, la_error *e) {
  const char *pane = getenv("TMUX_PANE");
  if (!pane_valid(pane)) { la_fail(e, "Cannot identify the enclosing managed pane"); return -1; }
  const char *inspect[] = {t->binary, "-S", t->socket, "display-message", "-p", "-t", pane, "#{session_name}", NULL};
  la_process_result result;
  int rc = command(inspect, &result, e); char source[64] = {0};
  if (!rc && result.bytes > 0 && result.bytes < sizeof(source) && result.output[result.bytes-1] == '\n') {
    memcpy(source, result.output, result.bytes-1);
  }
  la_process_free(&result);
  if (strncmp(source, "lie_", 4) || !la_valid_id(source+4)) { la_fail(e, "Enclosing pane is not a managed agent session"); return -1; }
  const char *list[] = {t->binary, "-S", t->socket, "list-clients", "-t", source, "-F", "#{client_name}|#{client_readonly}", NULL};
  if (la_process(list, NULL, 5000, 65536, NULL, NULL, &result, e)) { la_process_free(&result); return -1; }
  char controller[64] = {0}; char *observers[128]; size_t count = 0; unsigned writers = 0;
  rc = result.exit_code || result.truncated || result.timed_out ? -1 : 0;
  char *save = NULL;
  for (char *line = strtok_r(result.output, "\n", &save); !rc && line; line = strtok_r(NULL, "\n", &save)) {
    char *split = strchr(line, '|');
    if (!split || (strcmp(split+1, "0") && strcmp(split+1, "1"))) { rc = -1; break; }
    *split = 0;
    if (!input_client_name(line) || strlen(line) >= sizeof(controller)) { rc = -1; break; }
    if (split[1] == '0') { ++writers; strcpy(controller, line); }
    else if (count < sizeof(observers)/sizeof(*observers)) observers[count++] = line;
    else rc = -1;
  }
  if (rc || writers != 1) {
    la_process_free(&result); la_fail(e, "Cannot identify one input client in the enclosing session; attach from another terminal"); return -1;
  }
  /* The sole writable client is the only cooperative client able to launch a
   * command from this pane. Names are validated PTYs, never shell fragments.
   * All mutations below run on one tmux command queue without asynchronous
   * hooks or jobs between demotion, switch and the optional promotion. */
  char target[68], promote[160]; snprintf(target, sizeof(target), "=%s:", name);
  snprintf(promote, sizeof(promote), "switch-client -c %s -r -t %s", controller, name);
  const char *args[600]; size_t n = 0;
#define ARG(x) args[n++] = (x)
  ARG(t->binary); ARG("-S"); ARG(t->socket);
  ARG("source-file"); ARG(t->config); ARG(";");
  ARG("refresh-client"); ARG("-t"); ARG(controller); ARG("-f"); ARG("read-only,ignore-size"); ARG(";");
  if (take_control) {
    if (strcmp(name, source)) { ARG("detach-client"); ARG("-s"); ARG(name); ARG(";"); }
    else for (size_t i = 0; i < count; ++i) { ARG("detach-client"); ARG("-t"); ARG(observers[i]); ARG(";"); }
  }
  ARG("switch-client"); ARG("-c"); ARG(controller); ARG("-t"); ARG(name); ARG(";");
  if (take_control) { ARG("switch-client"); ARG("-c"); ARG(controller); ARG("-r"); ARG("-t"); ARG(name); }
  else { ARG("if-shell"); ARG("-F"); ARG("-t"); ARG(target); ARG("#{==:#{session_attached},1}"); ARG(promote); }
  ARG(NULL);
#undef ARG
  /* Keep the list output alive: its observer names are borrowed by argv. */
  execvp(t->binary, (char *const *)args);
  la_process_free(&result); la_fail(e, "Cannot switch managed tmux client: %s", strerror(errno)); return -1;
}

int la_tmux_attach(la_tmux *t, const char *root, const char *id, const char *cwd,
                    bool take_control, bool internal, la_error *e) {
  if (!isatty(STDIN_FILENO)) { la_fail(e, "Attach requires a terminal; use sessions --jsonl for status"); return -1; }
  if (!la_valid_id(id)) { la_fail(e, "Invalid session ID"); return -1; }
  char name[64]; snprintf(name, sizeof(name), "lie_%s", id);
  const char *outer = getenv("TMUX");
  if (outer && *outer && !internal) {
    char socket[108];
    const char *last = strrchr(outer, ','), *first = NULL;
    if (last) for (const char *p = last; p > outer; --p) if (p[-1] == ',') { first = p-1; break; }
    if (!first || (size_t)(first-outer) >= sizeof(socket)) { la_fail(e, "Cannot identify enclosing tmux server"); return -1; }
    memcpy(socket, outer, (size_t)(first-outer)); socket[first-outer] = 0;
    if (!strcmp(socket, t->socket)) {
      return managed_switch(t, name, take_control, e);
    } else {
      const char *args[] = {t->binary, "-S", socket, "new-window", "-n", "lie-agent", "-c", cwd,
        t->executable, "_attach", "--state-dir", root, "--session", id, take_control ? "--take-control" : "--attach-view", NULL};
      execvp(t->binary, (char *const *)args);
    }
  } else {
    /* Only this launcher child changes its environment, not the user's shell. */
    unsetenv("TMUX"); unsetenv("TMUX_PANE");
    /* Source may wait while loading, but attach and its first-client decision
     * are synchronous consecutive items on this client's tmux queue. */
    const char *args[] = {t->binary, "-S", t->socket, "source-file", t->config, ";",
      "attach-session", take_control ? "-d" : "-r", "-t", name, ";",
      "if-shell", "-F", "#{&&:#{==:#{session_attached},1},#{client_readonly}}", "switch-client -r", NULL};
    execvp(t->binary, (char *const *)args);
  }
  la_fail(e, "Cannot launch tmux client: %s", strerror(errno)); return -1;
}
