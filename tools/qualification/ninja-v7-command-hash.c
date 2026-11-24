/* SPDX-License-Identifier: MIT */
/* CPU-only audit helper. The externally supplied, hash-pinned rapidhash.h
 * retains its original BSD-2-Clause license. Nothing is installed or linked
 * into LIE products. See the custody intake record for its upstream source. */
#include "rapidhash.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc != 2 || strlen(argv[1]) > 65536) return 2;
    printf("%016" PRIx64 "\n", rapidhash(argv[1], strlen(argv[1])));
    return 0;
}
