/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "sqlite_router_row.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

struct sqlite_route_row route_row;

static bool save(int dir, const char *name, const void *values, size_t bytes) {
    int fd=openat(dir,name,O_NOFOLLOW|O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
    if (fd<0) return false;
    FILE *out=fdopen(fd,"wb");
    if (!out) { close(fd); return false; }
    bool ok=fwrite(values,1,bytes,out)==bytes;
    return fclose(out)==0 && ok;
}

int __real_main(int, char **);
int __wrap_main(int argc, char **argv) {
    int result=__real_main(argc,argv);
    if (result || argc<5) return result;
    if (route_row.failed || !route_row.projected || !route_row.selected || !route_row.weighted) {
        fprintf(stderr,"Incomplete block 17 router row (projection=%d selection=%d weights=%d failed=%d).\n",
                route_row.projected,route_row.selected,route_row.weighted,route_row.failed);
        return 1;
    }
    for (unsigned j=0;j<ROUTE_WIDTH;++j) if (!isfinite(route_row.input[j])) return 1;
    for (unsigned j=0;j<ROUTE_EXPERTS;++j) if (!isfinite(route_row.logits[j])) return 1;
    for (unsigned j=0;j<ROUTE_USED;++j) {
        if (route_row.ids[j]<0 || route_row.ids[j]>=ROUTE_EXPERTS ||
            !isfinite(route_row.weights[j]) || route_row.weights[j]<=0) return 1;
        for (unsigned k=0;k<j;++k) if (route_row.ids[k]==route_row.ids[j]) return 1;
    }
    int dir=open(argv[4],O_RDONLY|O_CLOEXEC|O_DIRECTORY|O_NOFOLLOW);
    if (dir<0) return 1;
    bool ok=save(dir,"router-input.f32",route_row.input,sizeof route_row.input) &&
            save(dir,"router-logits.f32",route_row.logits,sizeof route_row.logits) &&
            save(dir,"router-selected.i32",route_row.ids,sizeof route_row.ids) &&
            save(dir,"router-weights.f32",route_row.weights,sizeof route_row.weights);
    return close(dir)==0 && ok ? 0 : 1;
}
