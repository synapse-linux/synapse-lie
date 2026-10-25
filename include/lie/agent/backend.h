/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_BACKEND_H
#define LIE_AGENT_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#define LIE_AGENT_BACKEND_ABI 1u

/* Wire JSON never contains this structure or its pointers. All callbacks run
 * on the owning agent thread. Backend progress must not block that thread. */
typedef struct {
  uint32_t abi_version;
  size_t struct_size;
  uint64_t flags;
  size_t max_request_bytes;
  size_t max_event_bytes;
} lie_agent_backend_capabilities;

enum {
  LIE_AGENT_CAP_TEXT = UINT64_C(1) << 0,
  LIE_AGENT_CAP_TOOLS = UINT64_C(1) << 1,
  LIE_AGENT_CAP_REASONING = UINT64_C(1) << 2,
  LIE_AGENT_CAP_USAGE = UINT64_C(1) << 3,
  LIE_AGENT_CAP_RETIREMENT = UINT64_C(1) << 4
};

typedef enum {
  LIE_AGENT_EVENT_TEXT,
  LIE_AGENT_EVENT_REASONING,
  LIE_AGENT_EVENT_TOOL_DELTA,
  LIE_AGENT_EVENT_USAGE,
  LIE_AGENT_EVENT_TURN,
  LIE_AGENT_EVENT_ERROR,
  LIE_AGENT_EVENT_RETIRED
} lie_agent_event_kind;

typedef struct {
  uint64_t operation;
  uint64_t sequence;
  lie_agent_event_kind kind;
  const char *json;
  size_t json_bytes;
} lie_agent_backend_event;

/* Operation IDs are nonzero and strictly increase per adapter lifetime; an old
 * cancellation can never address a later admission. Rejection consumes no ID.
 * admit: 0 accepted, positive busy, negative rejected. next: 1 event, 0 no
 * event, negative failure. Each successful next has exactly one release.
 * cancel requests cancellation; it never implies numerical retirement.
 * close is refused while an event loan or operation remains live. */
typedef struct {
  uint32_t abi_version;
  size_t struct_size;
  void *context;
  int (*capabilities)(void *, lie_agent_backend_capabilities *);
  int (*admit)(void *, uint64_t operation, const char *json, size_t bytes);
  int (*progress)(void *, int timeout_ms);
  int (*next)(void *, lie_agent_backend_event *);
  void (*release)(void *, lie_agent_backend_event *);
  int (*cancel)(void *, uint64_t operation);
  int (*close)(void *);
} lie_agent_backend_ops;

#endif
