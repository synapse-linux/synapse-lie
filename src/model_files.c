/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/model_files.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { int descriptor; struct stat snapshot; } pinned_file;
struct lie_model_files {
    struct stat *witnesses;
    size_t witness_count, witness_capacity;
    pinned_file *pins;
    size_t count, capacity;
    int sealed;
};

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}
static int same(const struct stat *a, const struct stat *b) {
    return b->st_nlink && a->st_dev == b->st_dev && a->st_ino == b->st_ino &&
        a->st_size == b->st_size && a->st_mtim.tv_sec == b->st_mtim.tv_sec &&
        a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
        a->st_ctim.tv_sec == b->st_ctim.tv_sec &&
        a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}
static int grow(void **items, size_t *capacity, size_t count, size_t item_size) {
    if (count < *capacity) return 1;
    if (*capacity > SIZE_MAX / 2 / item_size) return 0;
    size_t next = *capacity ? *capacity * 2 : 4;
    void *result = realloc(*items, next * item_size);
    if (!result) return 0;
    *items = result;
    *capacity = next;
    return 1;
}
lie_status lie_model_files_open(lie_model_files **out, lie_error *error) {
    if (!out || *out) return fail(error, LIE_INVALID, "invalid model file owner");
    *out = calloc(1, sizeof(**out));
    return *out ? LIE_OK : fail(error, LIE_RESOURCE_LIMIT,
                               "cannot allocate model file owner");
}
lie_status lie_model_files_witness(lie_model_files *files, int descriptor,
                                   lie_error *error) {
    if (!files || files->sealed || files->count || descriptor < 0)
        return fail(error, LIE_INVALID, "invalid model file witness");
    struct stat snapshot;
    if (fstat(descriptor, &snapshot) || !snapshot.st_nlink)
        return fail(error, LIE_INVALID, "cannot witness model file before load");
    if (!grow((void **)&files->witnesses, &files->witness_capacity,
              files->witness_count, sizeof(snapshot)))
        return fail(error, LIE_RESOURCE_LIMIT, "cannot retain model file witness");
    files->witnesses[files->witness_count++] = snapshot;
    return LIE_OK;
}
lie_status lie_model_files_pin(lie_model_files *files, int descriptor,
                               lie_error *error) {
    if (!files || files->sealed || descriptor < 0 ||
        (files->witness_count && files->count >= files->witness_count))
        return fail(error, LIE_INVALID, "invalid model file pin");
    int duplicate = fcntl(descriptor, F_DUPFD_CLOEXEC, 0);
    if (duplicate < 0)
        return fail(error, LIE_RESOURCE_LIMIT, "cannot pin model identity file");
    struct stat snapshot;
    if (fstat(duplicate, &snapshot) || !snapshot.st_nlink) {
        close(duplicate);
        return fail(error, LIE_INVALID, "cannot inspect model identity file");
    }
    if (files->witness_count && !same(&files->witnesses[files->count], &snapshot)) {
        close(duplicate);
        return fail(error, LIE_INVALID,
                    "target, predictor or projector files changed during load");
    }
    if (!grow((void **)&files->pins, &files->capacity,
              files->count, sizeof(*files->pins))) {
        close(duplicate);
        return fail(error, LIE_RESOURCE_LIMIT, "cannot retain model identity file");
    }
    files->pins[files->count++] = (pinned_file){duplicate, snapshot};
    return LIE_OK;
}
lie_status lie_model_files_seal(lie_model_files *files, lie_error *error) {
    if (!files || files->sealed || !files->count ||
        (files->witness_count && files->count != files->witness_count))
        return fail(error, LIE_INVALID, "admitted model file set changed during load");
    files->sealed = 1;
    return LIE_OK;
}
lie_status lie_model_files_validate(const lie_model_files *files,
                                    lie_error *error) {
    if (!files || !files->sealed)
        return fail(error, LIE_INVALID, "model file set is not admitted");
    for (size_t i = 0; i < files->count; ++i) {
        struct stat current;
        if (fstat(files->pins[i].descriptor, &current) ||
            !same(&files->pins[i].snapshot, &current))
            return fail(error, LIE_INVALID, "model files changed after load");
    }
    return LIE_OK;
}
size_t lie_model_files_count(const lie_model_files *files) {
    return files && files->sealed ? files->count : 0;
}
int lie_model_files_descriptor(const lie_model_files *files, size_t index) {
    return files && files->sealed && index < files->count
        ? files->pins[index].descriptor : -1;
}
lie_status lie_model_files_close(lie_model_files **out, lie_error *error) {
    if (!out || !*out) return LIE_OK;
    lie_model_files *files = *out;
    for (size_t i = 0; i < files->count; ++i) {
        if (files->pins[i].descriptor >= 0) {
            int descriptor = files->pins[i].descriptor;
            files->pins[i].descriptor = -1;
            if (close(descriptor))
                return fail(error, LIE_BACKEND_FAILED,
                            "cannot close model identity descriptor");
        }
    }
    free(files->witnesses);
    free(files->pins);
    free(files);
    *out = NULL;
    return LIE_OK;
}
