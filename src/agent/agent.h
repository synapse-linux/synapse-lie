/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_INTERNAL_H
#define LIE_AGENT_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <json-c/json.h>

#define LA_VERSION "0.1.0-alpha.1"
#define LA_ID_BYTES 33
#define LA_ERROR_BYTES 512
#define LA_MESSAGE_LIMIT (4u * 1024u * 1024u)
#define LA_PATH_LIMIT 4096

typedef struct { char text[LA_ERROR_BYTES]; } la_error;
void la_fail(la_error *, const char *, ...);
int64_t la_now_ms(void);
int64_t la_monotonic_ms(void);
int la_id(char out[LA_ID_BYTES], la_error *);
bool la_valid_id(const char *);
int la_private_dir(const char *, la_error *);
int la_private_file(const char *, la_error *);
int la_state_root(const char *override, char out[LA_PATH_LIMIT], la_error *);
int la_join(char out[LA_PATH_LIMIT], const char *, const char *, la_error *);
json_object *la_json(const char *, size_t, la_error *);
const char *la_string(json_object *, const char *);

#endif
