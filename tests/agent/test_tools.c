/* SPDX-License-Identifier: MIT */
#include "tools.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static json_object *parse(const char *s) {
  la_error e = {{0}}; json_object *o = la_json(s, strlen(s), &e); assert(o); return o;
}
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }

int main(void) {
  char root[] = "/tmp/lie-agent-tools-XXXXXX"; assert(mkdtemp(root));
  la_error e = {{0}};
  la_tool_context ctx = {.workspace = root};
  char file[LA_PATH_LIMIT]; snprintf(file, sizeof(file), "%s/source.c", root);
  int fd = open(file, O_WRONLY | O_CREAT | O_EXCL, 0600); assert(fd >= 0);
  const char text[] = "int answer(void) { return 41; }\n";
  assert(write(fd, text, sizeof(text)-1) == (ssize_t)sizeof(text)-1); assert(!close(fd));
  json_object *a = parse("{\"path\":\"source.c\"}"), *result = la_tool_execute(&ctx, "read_file", a, &e);
  assert(result && !strcmp(la_string(result, "content"), text));
  json_object *patch = json_object_new_object();
  json_object_object_add(patch, "path", json_object_new_string("source.c"));
  json_object_object_add(patch, "expected_sha256", json_object_get(get(result, "sha256")));
  json_object_object_add(patch, "old_text", json_object_new_string("return 41"));
  json_object_object_add(patch, "new_text", json_object_new_string("return 42"));
  json_object_put(result);
  result = la_tool_execute(&ctx, "apply_patch", patch, &e); assert(result);
  assert(json_object_get_int64(get(result, "bytes")) == (int64_t)sizeof(text)-1);
  json_object_put(result);
  assert(!la_tool_execute(&ctx, "apply_patch", patch, &e));
  result = la_tool_execute(&ctx, "read_file", a, &e);
  assert(result && strstr(la_string(result, "content"), "return 42")); json_object_put(result);
  json_object_put(a); json_object_put(patch);
  a = parse("{\"path\":\"../outside\"}"); assert(!la_tool_execute(&ctx, "read_file", a, &e)); json_object_put(a);
  char link_path[LA_PATH_LIMIT]; snprintf(link_path, sizeof(link_path), "%s/link", root);
  assert(!symlink("/etc/passwd", link_path));
  a = parse("{\"path\":\"link\"}"); assert(!la_tool_execute(&ctx, "read_file", a, &e)); json_object_put(a);
  assert(!unlink(link_path));
  a = parse("{\"path\":\"source.c\",\"extra\":true}"); bool effect;
  assert(la_tool_validate("read_file", a, &effect, &e)); json_object_put(a);
  a = parse("{\"argv\":[\"/bin/sh\",\"-c\",\"printf 'command output'; exit 7\"],\"timeout_ms\":1000}");
  result = la_tool_execute(&ctx, "run_command", a, &e);
  assert(result && json_object_get_int(get(result, "exit_code")) == 7);
  assert(!strcmp(la_string(result, "output"), "command output")); json_object_put(result); json_object_put(a);
  a = parse("{\"argv\":[\"/bin/sh\",\"-c\",\"printf '\\\\000\\\\377'\"],\"timeout_ms\":1000}");
  result = la_tool_execute(&ctx, "run_command", a, &e);
  assert(result && !strcmp(la_string(result, "encoding"), "base64")); json_object_put(result); json_object_put(a);
  a = parse("{\"argv\":[\"/bin/sh\",\"-c\",\"sleep 5\"],\"timeout_ms\":50}");
  result = la_tool_execute(&ctx, "run_command", a, &e);
  assert(result && json_object_get_boolean(get(result, "timed_out"))); json_object_put(result); json_object_put(a);
  a = parse("{\"path\":\".\"}"); result = la_tool_execute(&ctx, "list_files", a, &e);
  assert(result && json_object_array_length(get(result, "entries")) == 1); json_object_put(result); json_object_put(a);
  /* File bytes differ from displayed characters; line endings are counted. */
  char unicode[LA_PATH_LIMIT]; snprintf(unicode, sizeof(unicode), "%s/unicode.txt", root);
  fd = open(unicode, O_WRONLY | O_CREAT | O_EXCL, 0600); assert(fd >= 0);
  const char utf8[] = "a\xc3\xa9\n";
  assert(write(fd, utf8, sizeof(utf8)-1) == (ssize_t)sizeof(utf8)-1); assert(!close(fd));
  a = parse("{\"path\":\"unicode.txt\"}"); result = la_tool_execute(&ctx, "read_file", a, &e); assert(result);
  patch = parse("{\"path\":\"unicode.txt\",\"old_text\":\"a\",\"new_text\":\"ab\"}");
  json_object_object_add(patch, "expected_sha256", json_object_get(get(result, "sha256")));
  json_object_put(result);
  result = la_tool_execute(&ctx, "apply_patch", patch, &e); assert(result);
  struct stat written; assert(!stat(unicode, &written));
  assert(written.st_size == 5 && json_object_get_int64(get(result, "bytes")) == written.st_size);
  json_object *observed = la_tool_execute(&ctx, "read_file", a, &e); assert(observed);
  assert(!strcmp(la_string(observed, "content"), "ab\xc3\xa9\n"));
  assert(!strcmp(la_string(result, "sha256"), la_string(observed, "sha256")));
  json_object_put(observed); json_object_put(result); json_object_put(a); json_object_put(patch);
  assert(!unlink(unicode));
  assert(!unlink(file)); assert(!rmdir(root));
  puts("Native tools: patch conflicts, path boundaries, actual exits, binary output and child timeout passed.");
  return 0;
}
