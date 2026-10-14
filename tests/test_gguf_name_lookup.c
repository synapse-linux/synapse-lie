/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/gguf.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void put_u32(unsigned char *buffer, size_t *at, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i)
        buffer[(*at)++] = (unsigned char)(value >> (8u * i));
}

static void put_u64(unsigned char *buffer, size_t *at, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i)
        buffer[(*at)++] = (unsigned char)(value >> (8u * i));
}

static int write_all(int fd, const unsigned char *buffer, size_t bytes) {
    size_t at = 0;
    while (at < bytes) {
        ssize_t written = write(fd, buffer + at, bytes - at);
        if (written <= 0) return 0;
        at += (size_t)written;
    }
    return 1;
}

int main(void) {
    static const char name[] = "tensor.weight";
    unsigned char gguf[224] = {0};
    size_t at = 0;
    put_u32(gguf, &at, UINT32_C(0x46554747));
    put_u32(gguf, &at, 3);
    put_u64(gguf, &at, 1);
    put_u64(gguf, &at, 0);
    put_u64(gguf, &at, sizeof(name) - 1);
    memcpy(gguf + at, name, sizeof(name) - 1);
    at += sizeof(name) - 1;
    put_u32(gguf, &at, 1);
    put_u64(gguf, &at, 32);
    put_u32(gguf, &at, 0);
    put_u64(gguf, &at, 0);
    assert(at == 69);

    char path[] = "/tmp/lie-gguf-name-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    assert(write_all(fd, gguf, sizeof(gguf)));
    assert(close(fd) == 0);

    lie_gguf_file *file = NULL;
    lie_error error = {0};
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    const lie_gguf_tensor_info *info = lie_gguf_file_tensor_at(file, 0);
    assert(info && info->name_bytes == sizeof(name) - 1);
    assert(memcmp(info->name, name, sizeof(name) - 1) == 0);
    assert(lie_gguf_file_tensor_find(file, name) == 0);
    assert(lie_gguf_file_tensor_find(file, info->name) == 0);

    lie_gguf_close(&file);
    assert(unlink(path) == 0);
    return 0;
}
