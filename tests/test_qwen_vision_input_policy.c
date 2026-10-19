/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_input.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

static uint32_t random_state=0x49b15a31u;
static uint32_t next_random(void) {
    random_state^=random_state<<13;
    random_state^=random_state>>17;
    random_state^=random_state<<5;
    return random_state;
}

static void reuse_cases(void) {
    const uint8_t a[]={1,2,3},b[]={1,2,4};
    int encoder_a=1,encoder_b=2;
    bool reuse=true;
    lie_error error={0};
    assert(lie_qwen_vision_input_reuse(true,true,1,a,3,a,3,&encoder_a,&encoder_a,&reuse,&error)==LIE_OK);
    assert(reuse);
    assert(lie_qwen_vision_input_reuse(true,true,1,a,3,b,3,&encoder_a,&encoder_a,&reuse,&error)==LIE_OK);
    assert(!reuse);
    assert(lie_qwen_vision_input_reuse(true,true,1,a,3,a,3,&encoder_a,&encoder_b,&reuse,&error)==LIE_OK);
    assert(!reuse);
    assert(lie_qwen_vision_input_reuse(true,true,0,NULL,0,NULL,0,NULL,NULL,&reuse,&error)==LIE_OK);
    assert(!reuse);
    assert(lie_qwen_vision_input_reuse(false,true,1,NULL,0,a,3,NULL,&encoder_a,&reuse,&error)==LIE_OK);
    assert(!reuse);
    assert(lie_qwen_vision_input_reuse(true,false,0,a,3,NULL,0,&encoder_a,NULL,&reuse,&error)==LIE_OK);
    assert(!reuse);
    assert(lie_qwen_vision_input_reuse(true,true,1,a,3,a,3,&encoder_a,NULL,&reuse,&error)==LIE_INVALID);
    assert(strcmp(error.message,"image input has no vision encoder")==0);
}

static void slice_cases(void) {
    lie_qwen_image_grid grids[16];
    lie_qwen_vision_inject_slice slices[16];
    lie_error error={0};
    for(unsigned trial=0;trial<10000;++trial) {
        const size_t n=1+next_random()%16;
        uint32_t offset=next_random()%20;
        for(size_t i=0;i<n;++i) {
            grids[i]=(lie_qwen_image_grid){offset,1+next_random()%5,1+next_random()%6};
            offset+=grids[i].height*grids[i].width+next_random()%9;
        }
        const uint32_t position=next_random()%(offset+40);
        const uint32_t count=next_random()%70;
        size_t written=99;
        assert(lie_qwen_vision_input_slices(grids,n,position,count,slices,16,&written,&error)==LIE_OK);
        size_t expected=0;
        for(size_t i=0;i<n;++i) {
            const uint32_t first=grids[i].offset;
            const uint32_t length=grids[i].height*grids[i].width;
            const uint32_t last=first+length;
            /* Independent per-token membership oracle checks sparse gaps,
             * partial first/last images and zero-token requests. */
            uint32_t first_token=UINT32_MAX,matched=0;
            for(uint32_t token=position;token<position+count;++token) {
                if(token>=first&&token<last) {
                    if(first_token==UINT32_MAX)first_token=token;
                    ++matched;
                }
            }
            if(!matched)continue;
            assert(expected<written);
            const lie_qwen_vision_inject_slice actual=slices[expected++];
            assert(actual.image_index==i);
            assert(actual.hidden_row==first_token-position);
            assert(actual.embedding_row==first_token-first);
            assert(actual.rows==matched);
            assert(actual.image_rows==length);
        }
        assert(written==expected);
    }
    size_t written=77;
    assert(lie_qwen_vision_input_slices(grids,1,grids[0].offset,1,NULL,0,&written,&error)==LIE_BUFFER_SMALL);
    assert(written==77);
    assert(lie_qwen_vision_input_slices(grids,1,UINT32_MAX,2,slices,16,&written,&error)==LIE_INVALID);
}

int main(void) {
    reuse_cases();
    slice_cases();
    return 0;
}
