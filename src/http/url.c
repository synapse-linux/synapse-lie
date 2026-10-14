/* SPDX-License-Identifier: MIT */
#include "server_internal.h"

static int hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}
bool lie_http_decode_component(char *s) {
    char *to = s;
    for (char *p = s; *p; ++p) {
        if (*p == '%') {
            if (!p[1] || !p[2] || hex(p[1]) < 0 || hex(p[2]) < 0) return false;
            char ch = (char)((hex(p[1]) << 4) | hex(p[2]));
            if (!ch || (unsigned char)ch < 32 || ch == 127) return false;
            *to++ = ch; p += 2;
        } else { if ((unsigned char)*p < 32) return false; *to++ = *p == '+' ? ' ' : *p; }
    }
    *to = 0; return true;
}
