/* SPDX-License-Identifier: MIT */
/* Derived from ds4.c@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e.
 * Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
 * Same Qwen35 split order/classes; counted input and failure propagation. */
static int utf8_len_from_first_byte(uint8_t c) {
    return c<0x80?1:(c&0xe0)==0xc0?2:(c&0xf0)==0xe0?3:(c&0xf8)==0xf0?4:1;
}
static uint32_t utf8_peek_one(const char *s, uint64_t len, uint64_t pos, uint64_t *next) {
    const uint8_t c0 = (uint8_t)s[pos];
    int n = utf8_len_from_first_byte(c0);
    if (pos + (uint64_t)n > len) n = 1;
    *next = pos + (uint64_t)n;

    if (n == 1) return c0;
    if (n == 2) {
        return ((uint32_t)(c0 & 0x1f) << 6) |
               ((uint32_t)((uint8_t)s[pos + 1] & 0x3f));
    }
    if (n == 3) {
        return ((uint32_t)(c0 & 0x0f) << 12) |
               ((uint32_t)((uint8_t)s[pos + 1] & 0x3f) << 6) |
               ((uint32_t)((uint8_t)s[pos + 2] & 0x3f));
    }
    return ((uint32_t)(c0 & 0x07) << 18) |
           ((uint32_t)((uint8_t)s[pos + 1] & 0x3f) << 12) |
           ((uint32_t)((uint8_t)s[pos + 2] & 0x3f) << 6) |
           ((uint32_t)((uint8_t)s[pos + 3] & 0x3f));
}

static uint64_t next_utf8_char(const char *s,uint64_t len,uint64_t pos) {
    uint64_t next;utf8_peek_one(s,len,pos,&next);return next;
}
static uint32_t ascii_tolower_cp(uint32_t cp) {
    return cp>='A'&&cp<='Z'?cp+('a'-'A'):cp;
}
#include "../third_party/ds4-spark-top5/ds4_qwen4_unicode.inc"

static bool qwen4_urange_has(const ds4_qwen4_urange *r, size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

#define DS4_QWEN4_CLASS(name_, cp_) \
    qwen4_urange_has(ds4_qwen4_##name_##_ranges, \
                     sizeof(ds4_qwen4_##name_##_ranges) / sizeof(ds4_qwen4_##name_##_ranges[0]), (cp_))

typedef struct {
    uint32_t cp;
    uint64_t next;
    bool valid;
    bool letter;
    bool mark;
    bool number;
    bool space;
} qwen4_char_info;

static qwen4_char_info qwen4_char_at(const char *s, uint64_t len, uint64_t pos) {
    qwen4_char_info c;
    memset(&c, 0, sizeof(c));
    if (pos >= len) return c;
    c.valid = true;
    c.cp = utf8_peek_one(s, len, pos, &c.next);
    c.letter = DS4_QWEN4_CLASS(letter, c.cp);
    c.mark = DS4_QWEN4_CLASS(mark, c.cp);
    c.number = DS4_QWEN4_CLASS(number, c.cp);
    c.space = DS4_QWEN4_CLASS(space, c.cp);
    return c;
}

/* Qwen3.8 pre-tokenization (tokenizer.ggml.pre = "qwen35"), the ordered
 * alternation
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} |
 *    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * with the Unicode classes generated from the `regex` module. */
static void bpe_tokenize_text_qwen35(const lie_qwen_gguf_tokenizer *vocab, const char *text, size_t len, token_vec *out) {
    uint64_t pos = 0;

    while (pos < len) {
        const uint64_t start = pos;
        qwen4_char_info cur = qwen4_char_at(text, len, pos);
        if (!cur.valid) break;

        if (cur.cp == '\'' && cur.next < len) {
            qwen4_char_info n1 = qwen4_char_at(text, len, cur.next);
            const uint32_t c1 = ascii_tolower_cp(n1.cp);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos = n1.next;
                bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
                continue;
            }
            if (n1.valid && n1.next < len) {
                qwen4_char_info n2 = qwen4_char_at(text, len, n1.next);
                const uint32_t c2 = ascii_tolower_cp(n2.cp);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos = n2.next;
                    bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
                    continue;
                }
            }
        }

        /* an optional non-letter prefix, then a run of letters and marks */
        {
            uint64_t run = UINT64_MAX;
            if (cur.letter || cur.mark) {
                run = cur.next;
            } else if (cur.cp != '\r' && cur.cp != '\n' && !cur.number) {
                qwen4_char_info n1 = qwen4_char_at(text, len, cur.next);
                if (n1.valid && (n1.letter || n1.mark)) run = n1.next;
            }
            if (run != UINT64_MAX) {
                pos = run;
                while (pos < len) {
                    qwen4_char_info scan = qwen4_char_at(text, len, pos);
                    if (!scan.valid || !(scan.letter || scan.mark)) break;
                    pos = scan.next;
                }
                bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
                continue;
            }
        }

        if (cur.number) {
            pos = cur.next;
            bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
            continue;
        }

        {
            qwen4_char_info punct = cur;
            uint64_t punct_pos = pos;
            if (cur.cp == ' ') {
                punct_pos = cur.next;
                punct = qwen4_char_at(text, len, punct_pos);
            }
            if (punct.valid && !punct.space && !punct.letter && !punct.mark && !punct.number) {
                pos = punct_pos;
                while (pos < len) {
                    qwen4_char_info scan = qwen4_char_at(text, len, pos);
                    if (!scan.valid || scan.space || scan.letter || scan.mark || scan.number) break;
                    pos = scan.next;
                }
                while (pos < len) {
                    qwen4_char_info scan = qwen4_char_at(text, len, pos);
                    if (!scan.valid || !(scan.cp == '\r' || scan.cp == '\n')) break;
                    pos = scan.next;
                }
                bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
                continue;
            }
        }

        if (cur.space) {
            uint64_t p = pos;
            uint64_t last_newline_end = 0;
            uint64_t last_ws_start = pos;
            int nspace = 0;
            while (p < len) {
                qwen4_char_info scan = qwen4_char_at(text, len, p);
                if (!scan.valid || !scan.space) break;
                last_ws_start = p;
                if (scan.cp == '\r' || scan.cp == '\n') last_newline_end = scan.next;
                p = scan.next;
                nspace++;
            }
            if (last_newline_end) {
                pos = last_newline_end;
            } else if (nspace > 1 && p < len) {
                pos = last_ws_start;
            } else {
                pos = p;
            }
            bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
            continue;
        }

        pos = cur.next;
        if (pos == start) pos = next_utf8_char(text, len, pos);
        bpe_emit_piece(vocab, (piece){ text + start, pos - start }, out);
                if(out->status!=LIE_OK)return;
    }
}
