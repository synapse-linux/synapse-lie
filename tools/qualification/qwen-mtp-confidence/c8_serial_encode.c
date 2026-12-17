/* SPDX-License-Identifier: MIT */
/* Independent check of fully rendered, trusted ASCII qualification prompts. */
#include "lie/qwen_gguf_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    lie_gguf_file *file = NULL;
    lie_qwen_gguf_tokenizer *vocab = NULL;
    lie_error error = {0};
    int rc = 1;
    if (argc < 2 || argc > 18 || lie_gguf_open(argv[1], &file, &error) != LIE_OK ||
        lie_qwen_gguf_tokenizer_create(file, 256u << 20, &vocab, &error) != LIE_OK)
        goto done;
    /* No row sizes means the original fixed 16 by 8192 control. */
    const int rows = argc == 2 ? 16 : argc - 2;
    for (int row = 0; row < rows; ++row) {
        char text[65536];
        int32_t tokens[16384];
        size_t expected = 8192;
        if (argc > 2) {
            char *end;
            unsigned long n = strtoul(argv[row+2], &end, 10);
            if (*end || !n || n > sizeof(tokens) / sizeof(*tokens)) goto done;
            expected = n;
        }
        size_t bytes = 0, count = 0;
        int ch;
        while ((ch = getchar()) != 0) {
            if (ch == EOF || bytes == sizeof(text)) goto done;
            text[bytes++] = (char)ch;
        }
        if (lie_qwen_gguf_tokenizer_encode(vocab, text, bytes, 1, tokens, expected,
                                           &count, &error) != LIE_OK || count != expected)
            goto done;
        for (size_t i = 0; i < count; ++i)
            if (printf("%d\n", (int)tokens[i]) < 0) goto done;
    }
    if (getchar() == EOF && !ferror(stdin) && fflush(stdout) == 0) rc = 0;
done:
    if (rc) fprintf(stderr, "Q2 qualification encoding failed. %s\n", error.message);
    lie_qwen_gguf_tokenizer_close(&vocab);
    lie_gguf_close(&file);
    return rc;
}
