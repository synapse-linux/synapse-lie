# SPDX-License-Identifier: MIT
"""Generate the private mixed-prompt bench client used by the Spark Q2 probe."""
import json
from pathlib import Path
import sys


def main():
    source, inputs, output = map(Path, sys.argv[1:])
    rows = json.loads(inputs.read_text())
    assert len(rows) == 8 and all(len(row) == 2048 for row in rows)
    assert len(set(map(tuple, rows))) == len(rows)
    assert all(type(token) is int and 0 <= token < 250880 for row in rows for token in row)

    text = source.read_text()

    def replace(before, after):
        nonlocal text
        assert text.count(before) == 1, before
        text = text.replace(before, after)

    replace('#include "core-frontier-details.inc"', '''#include "core-frontier-details.inc"
#include "spark-route-inputs.inc"''')
    replace('    consumer rows[LIE_CORE_JOBS]={0};lie_choices *choices=NULL;bool ok=false;unsigned finished=0;',
            '''    const bool distinct = getenv("LIE_DIAG_SPARK_DISTINCT_PROMPTS") != NULL;
    if (distinct && (r->kind != LIE_INPUT_TOKENS || r->token_count != 2048 ||
                     users > 8 || checkpoint || chat_choices)) {
        snprintf(error, 256, "Spark cohort probe requires raw 2048-token prompts");
        return false;
    }
    consumer rows[LIE_CORE_JOBS]={0};lie_choices *choices=NULL;bool ok=false;unsigned finished=0;''')
    replace('''        int rc=checkpoint?lie_core_submit_checkpoint(c,r,&o,&rows[i].job):
            lie_core_submit_steering(c,r,plan,&rows[i].job);''',
            '''        lie_core_request peer = *r;
        if (distinct) peer.tokens = spark_route_inputs[i];
        int rc=checkpoint?lie_core_submit_checkpoint(c,r,&o,&rows[i].job):
            lie_core_submit_steering(c,&peer,plan,&rows[i].job);''')
    replace('        witness *reference=chat_choices?&w[i]:w;',
            '        witness *reference=(chat_choices||distinct)?&w[i]:w;')
    replace('''        if(!w->prompt){
            w->prompt=input;w->count=n;input=NULL;
            char digest[65];if(!ids_hash(w->prompt,w->count,digest)){snprintf(error,256,"input digest failure");goto done;}
            json_object *in=event("input");number(in,"prompt_tokens",n);text(in,"physical_ids_sha256",digest);
            json_object_object_add(in,"physical_ids",ids_json(w->prompt,n));if(!emit(f,in))goto done;
        }else if(n!=w->count||memcmp(input,w->prompt,n*sizeof(*input))){free(input);snprintf(error,256,"physical prompt drift");goto done;}''',
            '''        witness *prompt = distinct ? &w[i] : w;
        if(!prompt->prompt){
            if (distinct && (n != 2048 || memcmp(input, spark_route_inputs[i], n * sizeof *input))) {
                free(input);snprintf(error,256,"distinct physical prompt drift");goto done;
            }
            prompt->prompt=input;prompt->count=n;input=NULL;
            char digest[65];if(!ids_hash(prompt->prompt,prompt->count,digest)){snprintf(error,256,"input digest failure");goto done;}
            json_object *in=event("input");number(in,"prompt_tokens",n);text(in,"physical_ids_sha256",digest);
            if (distinct) number(in, "user", i);
            json_object_object_add(in,"physical_ids",ids_json(prompt->prompt,n));if(!emit(f,in))goto done;
        }else if(n!=prompt->count||memcmp(input,prompt->prompt,n*sizeof(*input))){free(input);snprintf(error,256,"physical prompt drift");goto done;}''')
    replace('    free(encoded);free(w[0].prompt);for(unsigned i=0;i<LIE_CORE_JOBS;++i)free(w[i].output);',
            '''    free(encoded);
    for (unsigned i = 0; i < LIE_CORE_JOBS; ++i) {
        free(w[i].prompt);
        free(w[i].output);
    }''')
    output.mkdir()
    (output / 'core-bench.c').write_text(text)
    with (output / 'spark-route-inputs.inc').open('x') as out:
        out.write('static const int32_t spark_route_inputs[8][2048] = {\n')
        for row in rows:
            out.write('    {\n')
            for offset in range(0, len(row), 16):
                out.write('        ' + ', '.join(map(str, row[offset:offset + 16])) + ',\n')
            out.write('    },\n')
        out.write('};\n')


if __name__ == '__main__':
    main()
