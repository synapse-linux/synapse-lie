/* SPDX-License-Identifier: MIT */
/* Control residency on synthetic files only. Every actual read is checked
 * independently on the descriptor, byte offset and all 160 decoded values. */
#include <sys/mman.h>
static ino_t original, alternate;
static atomic_uint primary_reads, other_reads;
static bool audit;
static uintptr_t plain_base;

void *__real_mmap(void *, size_t, int, int, int, off_t);
void *__wrap_mmap(void *p, size_t n, int prot, int flags, int fd, off_t off) {
    void *view = __real_mmap(p,n,prot,flags,fd,off);
    if (fd >= 0 && n == BYTES && prot == PROT_NONE && off == 0) {
        struct stat st;
        assert(!fstat(fd, &st) && st.st_ino == alternate);
        plain_base = (uintptr_t)view;
    }
    return view;
}

int __wrap_mincore(void *p, size_t n, unsigned char *v) {
    assert(n > 0 && n <= 4096+320);
    bool plain = (uintptr_t)p >= plain_base && (uintptr_t)p - plain_base < BYTES;
    const char *masks = getenv("G01_MASKS");
    unsigned mask = audit ? (unsigned)(masks[plain]-'0') : 3;
    v[0] = mask & 1;
    if (n > 4096) v[1] = mask >> 1;
    return 0;
}

ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *p, size_t n, off_t off) {
    if (audit) {
        struct stat st;
        assert(!fstat(fd,&st) && n == 320);
        if (st.st_ino == original) {
            assert(off >= START);
            off_t row = off-START;
            assert(!(row%320) && row/320 < 16);
            ++primary_reads;
        } else {
            assert(st.st_ino == alternate && off >= 0 && !(off%320) && off/320 < 16);
            ++other_reads;
        }
    }
    return __real_pread(fd,p,n,off);
}
