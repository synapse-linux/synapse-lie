/* SPDX-License-Identifier: MIT */
/* HOST NOT-INFERENCE: schema language, delimiter states and ownership. */
#include "lie/schema_frontend.h"
#include "lie/grammar_composition.h"
#include "lie/qwen_chat.h"
#include "lie/output.h"
#include "lie/text.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static lie_json_value *parse(const char *s) {
  lie_json_value *v = NULL;
  assert(lie_json_value_parse(s, strlen(s), NULL, NULL, &v, NULL, NULL) == LIE_JSON_VALUE_OK);
  return v;
}
static bool accepts(const lie_grammar_program *p, const char *s) {
  lie_grammar_state *state = NULL; assert(lie_grammar_start(p, &state) == LIE_GRAMMAR_OK);
  for (size_t i = 0; s[i]; ++i) {
    lie_grammar_state *next = NULL;
    assert(lie_grammar_advance(p, state, (uint8_t)s[i], &next) == LIE_GRAMMAR_OK);
    lie_grammar_state_release(state); state = next;
  }
  bool ok = lie_grammar_complete(state); lie_grammar_state_release(state); return ok;
}
static lie_schema_frontend_output compile(const char *s, bool strict, const lie_tool_syntax *syntax) {
  lie_json_value *v = parse(s); lie_schema_frontend *f = NULL;
  lie_schema_frontend_error error; lie_schema_frontend_output out = {0};
  assert(lie_schema_frontend_create(NULL, &f, &error) == LIE_FRONTEND_OK);
  lie_schema_frontend_status rc = syntax
    ? lie_schema_frontend_compile_parameters(f, v, strict, syntax, &out, &error)
    : lie_schema_frontend_compile(f, v, strict, false, &out, &error);
  if (rc) fprintf(stderr, "schema refusal %u: %s\n", rc, error.schema_error.message ? error.schema_error.message : "");
  assert(rc == LIE_FRONTEND_OK);
  lie_schema_frontend_release(f); lie_json_value_release(v); return out;
}
static const char schema[] = "{\"type\":\"object\",\"additionalProperties\":false,"
  "\"properties\":{\"text\":{\"type\":\"string\",\"maxLength\":32},"
  "\"n\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":3},"
  "\"flags\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"},\"maxItems\":2}},"
  "\"required\":[\"text\",\"n\"]}";
static const char body[] = "<parameter=n>\n2\n</parameter>\n"
  "<parameter=text>\nline1\n\"quote\" \\ end\n</parameter>\n";
static void parameters(void) {
  lie_schema_frontend_output out = compile(schema, false, lie_qwen_tool_syntax());
  assert(accepts(out.compilation.program, body));
  assert(accepts(out.compilation.program,
    "<parameter=text>\n\n</parameter>\n<parameter=n>\n1\n</parameter>\n"));
  assert(accepts(out.compilation.program,
    "<parameter=flags>\n[true,false]\n</parameter>\n"
    "<parameter=text>\n\xf0\x9f\x8c\xb3\r\n</parameter>\n<parameter=n>\n3\n</parameter>\n"));
  const char *bad[] = {"", "{\"text\":\"a\",\"n\":1}",
    "<parameter=text>\na\n</parameter>\n",
    "<parameter=n>\n0\n</parameter>\n<parameter=text>\na\n</parameter>\n",
    "<parameter=n>\n4\n</parameter>\n<parameter=text>\na\n</parameter>\n",
    "<parameter=n>\ntrue\n</parameter>\n<parameter=text>\na\n</parameter>\n",
    "<parameter=n>\n1\n</parameter>\n<parameter=text>\na\n</parameter>\n<parameter=n>\n2\n</parameter>\n",
    "<parameter=extra>\n1\n</parameter>\n<parameter=text>\na\n</parameter>\n",
    "<parameter=n>\n1\n</parameter>\n<parameter=text>\n01234567890123456789012345678901234\n</parameter>\n",
    "<parameter=n>\n1\n</parameter>\n<parameter=text>\nliteral </parameter> inside\n</parameter>\n",
    "<parameter=n>\n1\n</parameter>\n<parameter=text>\n\xff\n</parameter>\n"};
  for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) assert(!accepts(out.compilation.program, bad[i]));
  lie_schema_frontend_output_release(&out);
  out = compile("{\"type\":\"object\",\"additionalProperties\":false}", true, lie_qwen_tool_syntax());
  assert(accepts(out.compilation.program, "") && accepts(out.compilation.program, " \n"));
  assert(!accepts(out.compilation.program, "<parameter=extra>\nx\n</parameter>\n"));
  lie_schema_frontend_output_release(&out);
  out = compile("{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{"
    "\"text\":{\"type\":\"string\",\"pattern\":\"^[ab]+$\",\"minLength\":2,\"maxLength\":3}},"
    "\"required\":[\"text\"]}", true, lie_qwen_tool_syntax());
  assert(accepts(out.compilation.program, "<parameter=text>\nab\n</parameter>\n"));
  assert(!accepts(out.compilation.program, "<parameter=text>\na\n</parameter>\n"));
  assert(!accepts(out.compilation.program, "<parameter=text>\naaab\n</parameter>\n"));
  assert(!accepts(out.compilation.program, "<parameter=text>\nac\n</parameter>\n"));
  lie_schema_frontend_output_release(&out);
  out = compile("{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{"
    "\"text\":{\"type\":\"string\",\"pattern\":\"^a\",\"enum\":[\"b\",\"ab\",\"a\\\"\\n\\\\\"]}},"
    "\"required\":[\"text\"]}", true, lie_qwen_tool_syntax());
  assert(accepts(out.compilation.program, "<parameter=text>\na\"\n\\\n</parameter>\n"));
  assert(accepts(out.compilation.program, "<parameter=text>\nab\n</parameter>\n"));
  assert(!accepts(out.compilation.program, "<parameter=text>\nb\n</parameter>\n"));
  lie_schema_frontend_output_release(&out);
}
typedef struct { lie_grammar_program *program; lie_lexeme_table *lexemes; bool stop; } composed;
static composed bind_composition(lie_grammar_composition *c,
    const lie_schema_frontend_output *base, const lie_schema_frontend_output *args) {
  lie_composition_view view; assert(lie_composition_describe(c, &view) == LIE_COMPOSITION_OK);
  composed out = {.stop = view.stop_only_when_complete};
  assert(lie_lexeme_table_create(NULL, &out.lexemes) == LIE_LEXEME_OK);
  for (size_t i = 0; i < view.grammar.lexeme_count; ++i) {
    const lie_composition_lexeme *origin = view.lexemes + i;
    const lie_lexeme_table *source = origin->program == base->compilation.program ? base->lexemes : args->lexemes;
    assert(origin->program == base->compilation.program || origin->program == args->compilation.program);
    assert(lie_lexeme_table_push(out.lexemes, lie_lexeme_table_at(source, origin->index)) == LIE_LEXEME_OK);
  }
  assert(lie_lexeme_table_seal(out.lexemes) == LIE_LEXEME_OK);
  view.grammar.predicates = lie_lexeme_table_predicates(out.lexemes);
  assert(lie_grammar_program_create(&view.grammar, &out.program) == LIE_GRAMMAR_OK);
  lie_composition_release(c); return out;
}
static void release_composed(composed *p) {
  lie_grammar_program_release(p->program); lie_lexeme_table_release(p->lexemes);
}
static void envelopes(void) {
  const lie_tool_syntax *syntax = lie_qwen_tool_syntax();
  lie_schema_frontend_output args = compile(schema, false, syntax);
  lie_schema_frontend_output base = compile("{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{}}", false, NULL);
  lie_composition_tool tool[] = {{(const uint8_t *)"exec", 4, args.compilation.program},
                               {(const uint8_t *)"other", 5, args.compilation.program}};
  char call[512], two[1100];
  snprintf(call, sizeof(call), "<tool_call>\n<function=exec>\n%s</function>\n</tool_call>", body);
  snprintf(two, sizeof(two), "%s\n%s", call, call);
  lie_composition_description d; lie_composition_description_init(&d);
  for (unsigned mask = 0; mask < 8; ++mask) {
    bool plain = mask & 1, required = mask & 2, parallel = mask & 4;
    lie_grammar_composition *c = NULL;
    assert(lie_composition_native_tools(&d, base.compilation.program, plain, tool, 2,
      required, parallel, syntax, &c) == LIE_COMPOSITION_OK);
    composed p = bind_composition(c, &base, &args);
    assert(accepts(p.program, call));
    assert(accepts(p.program, two) == parallel);
    assert(accepts(p.program, "{}") == !required);
    assert(accepts(p.program, "Some prose") == (plain && !required));
    assert(!accepts(p.program, "<tool_call>"));
    assert(!accepts(p.program, "<tool_call>\n<function=missing>"));
    char prose[600]; snprintf(prose, sizeof(prose), "Thinking about it. %s", call);
    assert(accepts(p.program, prose) == (plain && !required));
    snprintf(prose, sizeof(prose), "%s extra prose", call); assert(!accepts(p.program, prose));
    if (plain && required && !parallel) {
      lie_schema_frontend_output source = {.compilation = {.program = p.program}, .lexemes = p.lexemes};
      assert(lie_composition_reasoning_marker(&d, p.program, p.stop,
        "</analysis>", 11, &c) == LIE_COMPOSITION_OK);
      composed thought = bind_composition(c, &source, &source);
      snprintf(prose, sizeof(prose), "literal <tool_call> in reasoning</analysis>%s", call);
      assert(accepts(thought.program, prose));
      assert(!accepts(thought.program, call));
      release_composed(&thought);
    }
    release_composed(&p);
  }
  lie_grammar_composition *c = NULL;
  assert(lie_composition_native_tools(&d, base.compilation.program, true, tool + 1, 1,
    true, false, syntax, &c) == LIE_COMPOSITION_OK);
  composed p = bind_composition(c, &base, &args);
  /* Outputs independently retain lexemes after both compilation owners retire. */
  lie_schema_frontend_output_release(&base); lie_schema_frontend_output_release(&args);
  assert(!accepts(p.program, call));
  snprintf(call, sizeof(call), "<tool_call>\n<function=other>\n%s</function>\n</tool_call>", body);
  assert(accepts(p.program, call)); release_composed(&p);
  /* Different model-supplied syntax, same compiler and envelope policy. */
  lie_tool_syntax alternate = {LIE_TOOL_SYNTAX_ABI, sizeof(alternate), "[call]", "[/call]",
    "fn:", "{", "}", "arg:", "=", ";", ";"};
  char delimiter[] = ";"; alternate.parameter_close = delimiter;
  args = compile("{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"]}", true, &alternate);
  delimiter[0] = '!';
  assert(accepts(args.compilation.program, "arg:x=\"literal\";"));
  assert(!accepts(args.compilation.program, "arg:x=\"literal\"!"));
  lie_schema_frontend_output_release(&args);
}
static lie_grammar_lexeme *raw_excluding(uint32_t minimum, uint32_t maximum,
                                       const char *close, const char *reserved) {
  const lie_grammar_range classes[] = {{0, 1}, {1, 1}};
  const lie_unicode_range ranges[] = {{0, 0xd7ff}, {0xe000, 0x10ffff}};
  const uint8_t accepting[] = {1}; const uint32_t next[] = {0, 0};
  lie_regex_description d; lie_regex_description_init(&d);
  d.classes = classes; d.class_count = 2; d.ranges = ranges; d.range_count = 2;
  d.accepting = accepting; d.state_count = 1; d.transitions = next;
  lie_regex_program *regex = NULL; assert(lie_regex_create(&d, &regex) == LIE_REGEX_OK);
  lie_string_policy policy; lie_string_policy_init(&policy);
  policy.regex = regex; policy.scalar_only = true; policy.minimum = minimum; policy.maximum = maximum;
  lie_grammar_lexeme *quoted = NULL, *out = NULL;
  assert(lie_lexeme_string_create(NULL, &policy, &quoted) == LIE_LEXEME_OK);
  assert(lie_lexeme_delimited_excluding_create(NULL, quoted, (const uint8_t *)close,
    strlen(close), (const uint8_t *)reserved, reserved ? strlen(reserved) : 0, &out) == LIE_LEXEME_OK);
  lie_lexeme_release(quoted); lie_regex_release(regex); return out;
}
static lie_grammar_lexeme *raw(uint32_t minimum, uint32_t maximum, const char *close) {
  return raw_excluding(minimum, maximum, close, NULL);
}
static void raw_values(void) {
  lie_grammar_lexeme *p = raw(0, 7, "<end>");
  const char *good[] = {"<end>", "a<end>", "\"\\\n\r\t<end>", "\xe2\x82\xac\xf0\x9f\x8c\xb3<end>", "<enX<end>"};
  for (size_t i = 0; i < sizeof(good) / sizeof(*good); ++i) {
    const char *s = good[i]; lie_lexeme_match m; size_t n = 0; uint8_t state[LIE_LEXEME_RAW_STATE_BYTES];
    for (size_t j = 0; j < strlen(s); ++j) {
      assert(lie_lexeme_advance(p, state, n, (uint8_t)s[j], state, sizeof(state), &n, &m) == LIE_LEXEME_OK);
      assert(j + 1 == strlen(s) ? m.complete && !m.prefix : m.prefix && !m.complete);
      uint8_t copy[sizeof(state)]; memcpy(copy, state, n);
      assert(lie_lexeme_canonical(p, copy, n, 1) == LIE_LEXEME_OK);
      if (j + 1 < strlen(s)) {
        size_t a = n, b = n; lie_lexeme_match ma, mb;
        uint8_t original[sizeof(state)]; memcpy(original, state, n);
        assert(lie_lexeme_advance(p, original, a, (uint8_t)s[j+1], original, sizeof(original), &a, &ma) == LIE_LEXEME_OK);
        assert(lie_lexeme_advance(p, copy, b, (uint8_t)s[j+1], copy, sizeof(copy), &b, &mb) == LIE_LEXEME_OK);
        assert(ma.prefix == mb.prefix && ma.complete == mb.complete);
      }
    }
    assert(lie_lexeme_check(p, (const uint8_t *)s, strlen(s), &m) == LIE_LEXEME_OK && m.complete);
  }
  const char *bad[] = {"<end>x", "12345678<end>", "\xc0\x80<end>", "\xed\xa0\x80<end>", "\xf4\x90\x80\x80<end>"};
  for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
    lie_lexeme_match m; assert(lie_lexeme_check(p, (const uint8_t *)bad[i], strlen(bad[i]), &m) == LIE_LEXEME_OK && !m.complete && !m.prefix);
  }
  /* A byte-sized token carrying NUL must not reach the C text/output parser. */
  const uint8_t nul[] = {'x', 0, '<', 'e', 'n', 'd', '>'};
  lie_lexeme_match nul_match;
  assert(!lie_lexeme_allows(p, 0));
  assert(lie_lexeme_check(p, nul, sizeof(nul), &nul_match) == LIE_LEXEME_OK &&
    !nul_match.complete && !nul_match.prefix);
  uint8_t output[24]; memset(output, 0x5a, sizeof(output)); size_t n = 999; lie_lexeme_match m = {true, true};
  assert(lie_lexeme_advance(p, NULL, 0, 'a', output, 23, &n, &m) == LIE_LEXEME_RESOURCE);
  assert(n == 999 && m.prefix && m.complete && output[0] == 0x5a);
  lie_lexeme_release(p);
  /* Exhaust all short ASCII strings for an overlapping delimiter. Independent
   * oracle: first occurrence position is exactly the string's scalar length. */
  for (unsigned minimum = 0; minimum <= 3; ++minimum) {
    p = raw(minimum, 3, "aba");
    for (unsigned length = 0; length <= 7; ++length) {
      unsigned cases = 1u << length;
      for (unsigned bits = 0; bits < cases; ++bits) {
        char text[8]; for (unsigned i = 0; i < length; ++i) text[i] = (bits & (1u << i)) ? 'a' : 'b'; text[length] = 0;
        const char *first = strstr(text, "aba");
        bool expected = first && (size_t)(first-text) >= minimum && (size_t)(first-text) <= 3 && first + 3 == text + length;
        assert(lie_lexeme_check(p, (const uint8_t *)text, length, &m) == LIE_LEXEME_OK);
        assert(m.complete == expected);
      }
    }
    lie_lexeme_release(p);
  }
}
static void reserved_values(void) {
  /* Exhaust binary strings against independent substring oracles, including
   * marker/framing overlap. Framing may contain the marker; content may not. */
  const char *frames[] = {"aba", "baba", "aab"};
  const char *reserved[] = {"ab", "aba", "aa"};
  size_t checked = 0;
  for (size_t f = 0; f < 3; ++f) {
    lie_grammar_lexeme *p = raw_excluding(0, 7, frames[f], reserved[f]);
    for (unsigned n = 0; n <= 10; ++n) {
      for (unsigned bits = 0; bits < (1u << n); ++bits) {
        char text[11]; for (unsigned j = 0; j < n; ++j) text[j] = bits & (1u << j) ? 'a' : 'b'; text[n] = 0;
        const char *frame = strstr(text, frames[f]), *marker = strstr(text, reserved[f]);
        bool expected = frame && frame + strlen(frames[f]) == text + n &&
          frame - text <= 7 && (!marker || marker >= frame);
        lie_lexeme_match m;
        assert(lie_lexeme_check(p, (const uint8_t *)text, n, &m) == LIE_LEXEME_OK);
        if (m.complete != expected) fprintf(stderr, "reserved mismatch frame=%s marker=%s text=%s\n", frames[f], reserved[f], text);
        assert(m.complete == expected); ++checked;
      }
    }
    lie_lexeme_release(p);
  }
  lie_tool_syntax s = *lie_qwen_tool_syntax(); s.parameter_close = ":aa;"; s.parameter_reserved = "aa";
  lie_schema_frontend_output o = compile("{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"x\":{\"type\":\"string\",\"const\":\"a\"}},\"required\":[\"x\"]}", true, &s);
  assert(accepts(o.compilation.program, "<parameter=x>\na:aa;"));
  lie_schema_frontend_output_release(&o);
  printf("Reserved marker/framing exhaustive cases: %zu\n", checked);
}
static void refusals(void) {
  const char *schemas[] = {
    schema, /* strict requires every optional property too */
    "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"x\":{\"type\":[\"string\",\"null\"]}},\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"bad>key\":{\"type\":\"string\"}},\"required\":[\"bad>key\"]}",
    "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"x\":{\"type\":\"string\",\"const\":\"</parameter>\"}},\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"x\":{\"type\":\"string\",\"const\":\"a\\n</parameter>\\nb\"}},\"required\":[\"x\"]}"
  };
  for (size_t i = 0; i < sizeof(schemas) / sizeof(*schemas); ++i) {
    lie_schema_frontend *f = NULL; lie_schema_frontend_error error;
    assert(lie_schema_frontend_create(NULL, &f, &error) == LIE_FRONTEND_OK);
    lie_json_value *v = parse(schemas[i]); lie_schema_frontend_output out;
    memset(&out, 0x5a, sizeof(out)); unsigned char saved[sizeof(out)]; memcpy(saved, &out, sizeof(out));
    assert(lie_schema_frontend_compile_parameters(f, v, true, lie_qwen_tool_syntax(), &out, &error) != LIE_FRONTEND_OK);
    assert(!memcmp(saved, &out, sizeof(out)));
    lie_json_value_release(v); assert(error.schema_error.message);
    lie_schema_frontend_release(f);
  }
}
typedef union { max_align_t alignment; size_t bytes; } allocation_header;
typedef struct { size_t calls, fail, live; } memory;
static void *allocate(void *context, size_t bytes) {
  memory *m = context; if (++m->calls == m->fail) return NULL;
  allocation_header *p = malloc(sizeof(*p) + bytes); assert(p);
  p->bytes = bytes; ++m->live; return p + 1;
}
static void release(void *context, void *pointer) {
  memory *m = context; assert(m->live); --m->live;
  free((allocation_header *)pointer - 1);
}
static void lifetime_and_limits(void) {
  lie_json_value *v = parse("{\"type\":\"object\",\"additionalProperties\":false,"
    "\"properties\":{\"x\":{\"type\":\"string\",\"maxLength\":4},"
    "\"n\":{\"type\":\"string\",\"enum\":[\"yes\",\"no\"]}},\"required\":[\"x\",\"n\"]}");
  memory m = {0}; lie_schema_frontend_description d; lie_schema_frontend_description_init(&d);
  d.allocator = (lie_grammar_allocator){&m, allocate, release};
  lie_schema_frontend *f = NULL; lie_schema_frontend_output out = {0}; lie_schema_frontend_error error;
  assert(lie_schema_frontend_create(&d, &f, &error) == LIE_FRONTEND_OK);
  assert(lie_schema_frontend_compile_parameters(f, v, true, lie_qwen_tool_syntax(), &out, &error) == LIE_FRONTEND_OK);
  size_t calls = m.calls;
  lie_schema_frontend_release(f);
  assert(accepts(out.compilation.program, "<parameter=x>\na\n</parameter>\n<parameter=n>\nyes\n</parameter>\n"));
  lie_schema_frontend_output_release(&out); assert(m.live == 0);
  for (size_t fail = 1; fail <= calls; ++fail) {
    m = (memory){.fail = fail}; f = (void *)(uintptr_t)1;
    lie_schema_frontend_status rc = lie_schema_frontend_create(&d, &f, &error);
    if (rc == LIE_FRONTEND_OK) {
      memset(&out, 0x5a, sizeof(out)); uint8_t saved[sizeof(out)]; memcpy(saved, &out, sizeof(out));
      assert(lie_schema_frontend_compile_parameters(f, v, true, lie_qwen_tool_syntax(), &out, &error) != LIE_FRONTEND_OK);
      assert(!memcmp(saved, &out, sizeof(out))); lie_schema_frontend_release(f);
    } else assert(f == (void *)(uintptr_t)1);
    assert(!m.live);
  }
  lie_json_value_release(v);
  printf("Native allocation refusals retained and retired: %zu\n", calls);
  /* More than ten fields use a bounded ordered form, without dropping any
   * required field or admitting duplicate parameters. */
  char definition[4096] = "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{";
  char values[4096] = {0}; size_t used = strlen(definition), emitted = 0;
  for (unsigned i = 0; i < 11; ++i) {
    used += (size_t)snprintf(definition + used, sizeof(definition) - used,
      "%s\"p%u\":{\"type\":\"integer\"}", i ? "," : "", i);
    emitted += (size_t)snprintf(values + emitted, sizeof(values) - emitted,
      "<parameter=p%u>\n1\n</parameter>\n", i);
  }
  used += (size_t)snprintf(definition + used, sizeof(definition) - used, "},\"required\":[");
  for (unsigned i = 0; i < 11; ++i)
    used += (size_t)snprintf(definition + used, sizeof(definition) - used, "%s\"p%u\"", i ? "," : "", i);
  snprintf(definition + used, sizeof(definition) - used, "]}");
  out = compile(definition, true, lie_qwen_tool_syntax());
  assert(accepts(out.compilation.program, values));
  assert(!accepts(out.compilation.program, values + strlen("<parameter=p0>\n1\n</parameter>\n")));
  lie_schema_frontend_output_release(&out);
}
static void output_round_trip(void) {
  static const char text_schema[] = "{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},"
    "\"additionalProperties\":false,\"required\":[\"text\"]}";
  lie_chat_tool tool = {"exec", "Execute", text_schema, NULL};
  lie_output_policy policy = {&tool, 1, LIE_TOOLS_REQUIRED, false, NULL};
  lie_schema_frontend_output grammar = compile(text_schema, true, lie_qwen_tool_syntax());
  const char *values[] = {"printf('<tool_call>')", "line\r", "\n\r", "  spaces  ", "\xe2\x82\xac\xf0\x9f\x8c\xb3", ""};
  for (size_t i = 0; i < sizeof(values) / sizeof(*values); ++i) {
    char parameters[256], call[512], error[256];
    snprintf(parameters, sizeof(parameters), "<parameter=text>\n%s\n</parameter>\n", values[i]);
    assert(accepts(grammar.compilation.program, parameters));
    snprintf(call, sizeof(call), "<tool_call>\n<function=exec>\n%s</function>\n</tool_call>", parameters);
    lie_output_turn out = {0};
    bool ok = lie_output_parse(&policy, call, strlen(call), true, "fixture", &out, error);
    if (!ok) fprintf(stderr, "Native parse refused literal case %zu: %s\n", i, error);
    assert(ok && out.count == 1);
    lie_json_value *decoded = parse(out.calls[0].arguments_json);
    const lie_json_value *value = lie_json_value_find(decoded, "text", 4);
    size_t bytes = 0; const char *actual = lie_json_value_string(value, &bytes);
    if (!actual || bytes != strlen(values[i]) || memcmp(actual, values[i], bytes))
      fprintf(stderr, "Native argument drift case %zu: actual=%s\n", i, out.calls[0].arguments_json);
    assert(actual && bytes == strlen(values[i]) && !memcmp(actual, values[i], bytes));
    lie_json_value_release(decoded);
    lie_output_turn previous = {0};
    for (size_t n = 0; n <= strlen(call); ++n) {
      if (!lie_utf8_valid(call, n, false)) continue;
      lie_output_turn current = {0};
      assert(lie_output_preview(&policy, call, n, "fixture", &current));
      assert(current.count >= previous.count);
      for (size_t k = 0; k < previous.count; ++k) {
        assert(current.calls[k].arguments_bytes >= previous.calls[k].arguments_bytes);
        assert(!memcmp(current.calls[k].arguments_json, previous.calls[k].arguments_json, previous.calls[k].arguments_bytes));
      }
      lie_output_turn_clear(&previous); previous = current;
    }
    assert(previous.count == 1 && !strcmp(previous.calls[0].arguments_json, out.calls[0].arguments_json));
    lie_output_turn_clear(&previous); lie_output_turn_clear(&out);
  }
  lie_schema_frontend_output_release(&grammar);
}
static void typed_marker_round_trip(void) {
  const char *schema_text = "{\"type\":\"object\",\"additionalProperties\":false,"
    "\"properties\":{\"payload\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"payload\"]}";
  lie_chat_tool tool = {"exec", "Execute", schema_text, NULL};
  lie_output_policy policy = {&tool, 1, LIE_TOOLS_REQUIRED, false, NULL};
  lie_schema_frontend_output grammar = compile(schema_text, true, lie_qwen_tool_syntax());
  const char *values[] = {"[\"</parameter>\",\"<tool_call>\"]", "[\"escaped \\\"</parameter>\"]",
    "[\"slash \\\\</parameter>\"]", "[\"line\\n</parameter>\"]"};
  for (size_t i = 0; i < sizeof(values) / sizeof(*values); ++i) {
    char parameters[256], call[512], error[256];
    snprintf(parameters, sizeof(parameters), "<parameter=payload>\n%s\n</parameter>\n", values[i]);
    assert(accepts(grammar.compilation.program, parameters));
    snprintf(call, sizeof(call), "<tool_call>\n<function=exec>\n%s</function>\n</tool_call>", parameters);
    lie_output_turn out = {0}; bool ok = lie_output_parse(&policy, call, strlen(call), true, "json-marker", &out, error);
    if (!ok) fprintf(stderr, "Typed marker case %zu refused: %s\n", i, error);
    assert(ok && out.count == 1);
    lie_json_value *decoded = parse(out.calls[0].arguments_json), *expected = parse(values[i]);
    const lie_json_value *payload = lie_json_value_find(decoded, "payload", 7);
    assert(lie_json_value_type(payload) == LIE_JSON_VALUE_ARRAY && lie_json_value_size(payload) == lie_json_value_size(expected));
    for (size_t j = 0; j < lie_json_value_size(expected); ++j) {
      size_t a = 0, b = 0;
      const char *x = lie_json_value_string(lie_json_value_at(payload, false, j), &a);
      const char *y = lie_json_value_string(lie_json_value_at(expected, false, j), &b);
      assert(x && y && a == b && !memcmp(x, y, a));
    }
    lie_json_value_release(decoded); lie_json_value_release(expected);
    lie_output_turn previous = {0};
    for (size_t n = 0; n <= strlen(call); ++n) {
      lie_output_turn current = {0}; assert(lie_output_preview(&policy, call, n, "json-marker", &current));
      assert(current.count >= previous.count);
      for (size_t j = 0; j < previous.count; ++j) {
        assert(current.calls[j].arguments_bytes >= previous.calls[j].arguments_bytes);
        assert(!memcmp(current.calls[j].arguments_json, previous.calls[j].arguments_json, previous.calls[j].arguments_bytes));
      }
      lie_output_turn_clear(&previous); previous = current;
    }
    assert(previous.count == 1 && !strcmp(previous.calls[0].arguments_json, out.calls[0].arguments_json));
    lie_output_turn_clear(&previous); lie_output_turn_clear(&out);
  }
  lie_schema_frontend_output_release(&grammar);
}
int main(void) {
  raw_values(); reserved_values(); parameters(); envelopes(); refusals(); lifetime_and_limits(); output_round_trip(); typed_marker_round_trip();
  puts("Native tool grammar: HOST NOT-INFERENCE; provider activation remains separate");
  return 0;
}
