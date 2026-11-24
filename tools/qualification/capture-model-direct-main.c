/* SPDX-License-Identifier: MIT */
/* Reuse the qualified post-main HSA image bridge without the phase observer.
 * No clock, marker, hot wrapper or synchronization is added to model work. */
#include "prefill-boundary-probe.h"
#include <stdlib.h>
int lie_diag_prefill_run(int argc,char **argv,int (*client_main)(int,char **)) {
    const char *phase=getenv("LIE_DIAG_PREFILL_BOUNDARIES");
    if(!client_main || (phase && *phase))return 1;
    return client_main(argc,argv);
}
