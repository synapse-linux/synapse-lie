/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/model_files.h"
#include <assert.h>
#include <fcntl.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int temporary(char path[]) {
    int descriptor = mkstemp(path);
    assert(descriptor >= 0);
    assert(write(descriptor, "model", 5) == 5);
    return descriptor;
}
int main(void) {
    lie_error error = {{0}};
    char path[] = "/tmp/lie-model-files-XXXXXX";
    int descriptor = temporary(path);
    lie_model_files *files = NULL;
    assert(lie_model_files_open(&files, &error) == LIE_OK);
    assert(lie_model_files_witness(files, descriptor, &error) == LIE_OK);
    assert(lie_model_files_seal(files, &error) == LIE_INVALID);
    assert(lie_model_files_pin(files, descriptor, &error) == LIE_OK);
    assert(lie_model_files_seal(files, &error) == LIE_OK);
    int retained = lie_model_files_descriptor(files, 0);
    assert(retained >= 0 && retained != descriptor);
    assert(lie_model_files_count(files) == 1);
    assert(lie_model_files_descriptor(files, 1) == -1);
    assert(lie_model_files_validate(files, &error) == LIE_OK);
    assert(lie_model_files_pin(files, descriptor, &error) == LIE_INVALID);
    assert(close(descriptor) == 0);
    assert(lie_model_files_validate(files, &error) == LIE_OK);
    assert(ftruncate(retained, 3) == 0);
    assert(lie_model_files_validate(files, &error) == LIE_INVALID);
    assert(lie_model_files_close(&files, &error) == LIE_OK && !files);
    assert(unlink(path) == 0);

    char other[] = "/tmp/lie-model-files-XXXXXX";
    descriptor = temporary(other);
    assert(lie_model_files_open(&files, &error) == LIE_OK);
    assert(lie_model_files_witness(files, descriptor, &error) == LIE_OK);
    assert(ftruncate(descriptor, 4) == 0);
    assert(lie_model_files_pin(files, descriptor, &error) == LIE_INVALID);
    assert(lie_model_files_count(files) == 0);
    assert(lie_model_files_close(&files, &error) == LIE_OK);
    assert(close(descriptor) == 0);
    assert(unlink(other) == 0);

    char target[] = "/tmp/lie-model-target-XXXXXX";
    char projector[] = "/tmp/lie-model-projection-XXXXXX";
    int target_fd = temporary(target);
    int projector_fd = temporary(projector);
    assert(lie_model_files_open(&files, &error) == LIE_OK);
    assert(lie_model_files_witness(files, target_fd, &error) == LIE_OK);
    assert(lie_model_files_witness(files, projector_fd, &error) == LIE_OK);
    assert(lie_model_files_pin(files, projector_fd, &error) == LIE_INVALID);
    assert(lie_model_files_pin(files, target_fd, &error) == LIE_OK);
    assert(lie_model_files_seal(files, &error) == LIE_INVALID);
    assert(lie_model_files_pin(files, projector_fd, &error) == LIE_OK);
    assert(lie_model_files_seal(files, &error) == LIE_OK);
    assert(lie_model_files_count(files) == 2);
    assert(lie_model_files_validate(files, &error) == LIE_OK);
    assert(lie_model_files_close(&files, &error) == LIE_OK);
    assert(close(target_fd) == 0 && close(projector_fd) == 0);
    assert(unlink(target) == 0 && unlink(projector) == 0);

    char closed[] = "/tmp/lie-model-closed-XXXXXX";
    descriptor = temporary(closed);
    assert(lie_model_files_open(&files, &error) == LIE_OK);
    assert(lie_model_files_pin(files, descriptor, &error) == LIE_OK);
    assert(lie_model_files_seal(files, &error) == LIE_OK);
    assert(close(lie_model_files_descriptor(files, 0)) == 0);
    assert(lie_model_files_close(&files, &error) == LIE_BACKEND_FAILED);
    assert(files != NULL);
    assert(lie_model_files_close(&files, &error) == LIE_OK && !files);
    assert(close(descriptor) == 0 && unlink(closed) == 0);
    return 0;
}
