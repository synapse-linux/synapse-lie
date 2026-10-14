/* SPDX-License-Identifier: MIT */
    for (unsigned i=0;i<4;++i) { out[i]=1/(1+expf(-(mix[i]*scale[0]+base[i])))+1e-6f; out[4+i]=2/(1+expf(-(mix[4+i]*scale[1]+base[4+i]))); }
    float c[16];
    for (unsigned r=0;r<4;++r) {
        float maximum=-INFINITY,sum=0;
        for (unsigned j=0;j<4;++j) { c[r*4+j]=mix[8+r*4+j]*scale[2]+base[8+r*4+j]; maximum=fmaxf(maximum,c[r*4+j]); }
        for (unsigned j=0;j<4;++j) { c[r*4+j]=expf(c[r*4+j]-maximum); sum+=c[r*4+j]; }
        for (unsigned j=0;j<4;++j) c[r*4+j]=c[r*4+j]/sum+1e-6f;
    }
    for (unsigned pass=0;pass<20;++pass) {
        if (pass) for (unsigned r=0;r<4;++r) { float sum=1e-6f; for (unsigned j=0;j<4;++j) sum+=c[r*4+j]; for (unsigned j=0;j<4;++j) c[r*4+j]/=sum; }
        for (unsigned j=0;j<4;++j) { float sum=1e-6f; for (unsigned r=0;r<4;++r) sum+=c[r*4+j]; for (unsigned r=0;r<4;++r) c[r*4+j]/=sum; }
    }
    for (unsigned i=0;i<16;++i) out[8+i]=c[i];
