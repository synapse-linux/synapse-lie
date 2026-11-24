/* SPDX-License-Identifier: MIT */
/* CPU-only synthetic parser boundary; no task history, model or HTTP client. */
#include "lie/chat.h"
#include <assert.h>
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const size_t sizes[] = {1, LIE_CHAT_MAX_MESSAGES - 1,
                           LIE_CHAT_MAX_MESSAGES, LIE_CHAT_MAX_MESSAGES + 1};
    for (size_t cell = 0; cell < sizeof(sizes) / sizeof(*sizes); ++cell) {
        size_t count = sizes[cell];
        json_object *root = json_object_new_object();
        json_object *messages = json_object_new_array_ext((int)count);
        assert(root && messages);
        json_object_object_add(root, "model", json_object_new_string("CPU-only"));
        json_object_object_add(root, "messages", messages);
        for (size_t i = 0; i < count; ++i) {
            json_object *message = json_object_new_object();
            assert(message);
            json_object_object_add(message, "role",
                json_object_new_string(i % 2 ? "assistant" : "user"));
            json_object_object_add(message, "content", json_object_new_string("x"));
            assert(json_object_array_add(messages, message) == 0);
        }
        const char *body = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
        assert(body && strlen(body) < 8u * 1024u * 1024u);
        lie_chat_request *request = calloc(1, sizeof(*request));
        assert(request);
        char error[256];
        bool accepted = lie_chat_parse(body, strlen(body), "CPU-only", request, error);
        assert(accepted == (count <= LIE_CHAT_MAX_MESSAGES));
        if (accepted) {
            assert(request->count == count && !error[0]);
            lie_chat_free(request);
        } else {
            assert(!request->count && !request->json_owner);
            assert(!strcmp(error, "invalid_messages"));
        }
        printf("{\"messages\":%zu,\"body_bytes\":%zu,\"accepted\":%s,"
               "\"error\":\"%s\",\"CPU_only\":true}\n",
               count, strlen(body), accepted ? "true" : "false", error);
        free(request);
        json_object_put(root);
    }
    return 0;
}
