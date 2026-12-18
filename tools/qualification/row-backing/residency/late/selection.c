/* SPDX-License-Identifier: MIT */
#include "selection.h"
#include <assert.h>

int main(void) {
    for (size_t i = 0; i <= 21; ++i) {
        size_t start = i*1024;
        bool wanted = i >= 8 && i < 20 && i%2 == 0;
        assert(g01_late_prompt(true, true, 262273, start, 2048) == wanted);
        assert(!g01_late_prompt(false, true, 262273, start, 2048));
        assert(!g01_late_prompt(true, false, 262273, start, 2048));
        assert(!g01_late_prompt(true, true, 262272, start, 2048));
        assert(!g01_late_prompt(true, true, 262273, start, 2047));
        assert(!g01_late_prompt(true, true, 262273, start, 1));
    }
}
