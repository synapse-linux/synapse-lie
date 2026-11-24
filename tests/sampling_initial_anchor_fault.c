/* SPDX-License-Identifier: MIT */
/* Synthetic HOST server only: fail final I/O after performing the real call.
 * Restrict the fault to the new sidecar, leaving trace/HTTP descriptors intact. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int __real_fsync(int);
int __real_close(int);
int __wrap_fsync(int);
int __wrap_close(int);

static int anchor_fd(int fd) {
  char path[64], target[4096];
  int n=snprintf(path,sizeof(path),"/proc/self/fd/%d",fd);
  if(n<0 || (size_t)n>=sizeof(path))return 0;
  ssize_t size=readlink(path,target,sizeof(target)-1);
  if(size<0)return 0;
  target[size]='\0';
  const char *base=strrchr(target,'/');
  return base && !strcmp(base+1,"sampling-initial-targets.jsonl");
}
int __wrap_fsync(int fd) {
  int fault=getenv("LIE_TEST_INITIAL_ANCHOR_FSYNC_FAILURE") && anchor_fd(fd);
  int rc=__real_fsync(fd);
  if(fault){errno=EIO;return -1;}
  return rc;
}
int __wrap_close(int fd) {
  int fault=getenv("LIE_TEST_INITIAL_ANCHOR_CLOSE_FAILURE") && anchor_fd(fd);
  int rc=__real_close(fd);
  if(fault){errno=EIO;return -1;}
  return rc;
}
