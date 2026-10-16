/* SPDX-License-Identifier: MIT */
/* Linked only into the CPU synthetic server, never a product. */
#include <stdlib.h>
#include <uv.h>

int __real_uv_poll_start(uv_poll_t *, int, uv_poll_cb);
int __wrap_uv_poll_start(uv_poll_t *, int, uv_poll_cb);
int __wrap_uv_poll_start(uv_poll_t *poll, int events, uv_poll_cb callback) {
  if (getenv("LIE_TEST_WORKER_POLL_START_FAILURE")) return UV_EINVAL;
  return __real_uv_poll_start(poll, events, callback);
}
