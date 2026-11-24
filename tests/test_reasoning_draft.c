/* SPDX-License-Identifier: MIT */
#include "../src/reasoning_draft.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static void check(const char *text, bool expected) {
    lie_reasoning_draft *s = lie_reasoning_draft_create();
    assert(s);
    for (size_t i = 0; text[i]; ++i)
        lie_reasoning_draft_token(s, text + i, 1);
    assert(lie_reasoning_draft_matched(s) == expected);
    free(s);
}

int main(void) {
    check("{\"a\":1}\n{\"a\":1.5}", true);
    check("{\"nested\":[{},[]],\"x\":\"}\\\"\"}\n  {\"x\":\"{}\",\"nested\":[1]}", true);
    check("{\"a\":false}\n{\"a\":0}", false);
    check("{\"a\":[]}\n{\"a\":{}}", false);
    check("{\"a\":true}\n{\"b\":true}", false);
    check("{\"a\":1}\n{\"a\":1,\"\\u0061\":2}", false);
    check("{\"a\":1}\n{\"\\u0061\":2}", true);
    check(" {}\n{}", false);
    check("text {\"a\":1}\n{\"a\":2}", false);
    check("{\"a\":1}\ncomment\n{\"a\":2}", false);
    check("{\"a\":1} {\"a\":2}", false);
    check("{\"a\":1}\n{\"a\":[}", false);
    check("{\"a\":1}\n{\"a\":NaN}", false);
    check("{\"a\":1}\n{\"a\":2}\n", false); /* Extra committed physical token. */
    lie_reasoning_draft *s = lie_reasoning_draft_create();
    assert(s);
    const char first[] = "{\"a\":1}";
    lie_reasoning_draft_token(s, first, sizeof(first) - 1);
    assert(lie_reasoning_draft_single_step(s));
    assert(lie_reasoning_draft_ended(s) && !lie_reasoning_draft_matched(s));
    const char second[] = "\n{\"a\":2}\n";
    lie_reasoning_draft_token(s, second, sizeof(second) - 1);
    assert(lie_reasoning_draft_matched(s)); /* Same token includes whitespace. */
    lie_reasoning_draft_token(s, "", 0);
    assert(!lie_reasoning_draft_matched(s) && !lie_reasoning_draft_ended(s));
    for (unsigned i = 0; i < 257; ++i) lie_reasoning_draft_token(s, " ", 1);
    assert(!lie_reasoning_draft_single_step(s));
    const char open[] = "\n{\"a\":\"";
    lie_reasoning_draft_token(s, open, sizeof(open) - 1);
    for (unsigned i = 0; i < 17000; ++i) lie_reasoning_draft_token(s, "a", 1);
    lie_reasoning_draft_token(s, "\"}", 2);
    assert(!lie_reasoning_draft_single_step(s) && !lie_reasoning_draft_matched(s));
    assert(!lie_reasoning_draft_ended(s));
    free(s);
}
