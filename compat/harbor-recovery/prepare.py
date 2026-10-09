# SPDX-License-Identifier: MIT
"""Produce a hash-bound patch in this repository, without changing Harbor."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent.parent
source = root / 'evidence/halo-reasoning-core19-q2-20261009-r1/installed-harbor-reference'
staged = root / 'evidence/harbor-recovery-patch/staged/harbor'
names = ['llms/lite_llm.py', 'llms/chat.py', 'agents/terminus_2/terminus_2.py']
texts = {n: (source / n).read_text() for n in names}
expected = ['8faa5941aee862bdb9c020874ec721e348165a9b907c5a3509381a2ab50ec5a8',
            'cb986e957a8d0239d7a1d0b7d700efbba249684d56bda9f908d5cb3d6f580ed1',
            'c6b72b8c6289809b2ff3a3009b8f118fa1edb1da205f48d0b56c6938a49cb12f']
for n, digest in zip(names, expected):
    assert hashlib.sha256(texts[n].encode()).hexdigest() == digest, ('source mismatch', n)
original = dict(texts)
def change(name, old, new):
    assert texts[name].count(old) == 1, (name, old[:80], texts[name].count(old))
    texts[name] = texts[name].replace(old, new)

llm, chat, agent = names
notice = '# Modified by Synapse LIE: bounded recovery/accounting compatibility.\n# Upstream Apache-2.0; additions MIT. See compatibility bundle notices.\n'
for n in names:
    texts[n] = notice + texts[n]
texts[llm] = 'from harbor.llms.recovery import reasoning_items\n' + texts[llm]
change(llm, '        if self._use_responses_api:\n',
       '        require_format = kwargs.pop("require_response_format", False)\n'
       '        if require_format and response_format is None:\n'
       '            raise ValueError("require_response_format needs an explicit schema")\n'
       '        if require_format:\n'
       '            kwargs["drop_params"] = False\n'
       '        if self._use_responses_api:\n')
change(llm, 'if response_format is not None and not self._supports_response_format:',
       'if response_format is not None and not self._supports_response_format and not require_format:')
start = texts[llm].index('        # Sometimes the LLM returns a response with a finish reason')
end = texts[llm].index('\n    def _extract_token_ids', start)
old = texts[llm][start:end]
reply = old[old.index('        return LLMResponse('):].replace('return LLMResponse(', 'reply = LLMResponse(', 1)
prefix = old[:old.index('        return LLMResponse(')]
prefix = prefix.replace('            raise exc', '            exc.llm_response = reply\n            exc.request_id = response.get("id")\n            raise exc')
change(llm, old, reply + '\n' + prefix + '        return reply\n')
change(llm, '        reasoning_content = None\n', '        typed_reasoning, reasoning_content = reasoning_items(response)\n')
start = texts[llm].index('        # Check for truncation via response status')
old = texts[llm][start:]
assert old.rstrip().endswith(')')
reply = old[old.index('        response_id = getattr(response, "id", None)'):]
reply = reply.replace('return LLMResponse(', 'reply = LLMResponse(', 1)
reply = reply.replace('            response_id=response_id,', '            response_id=response_id,\n            extra={"reasoning_items": typed_reasoning},')
prefix = old[:old.index('        response_id = getattr(response, "id", None)')]
prefix = prefix.replace('                raise OutputLengthExceededError(', '                exc = OutputLengthExceededError(', 1)
prefix = prefix.rstrip() + '\n                exc.llm_response = reply\n                exc.request_id = response_id\n                raise exc\n'
change(llm, old, reply + '\n' + prefix + '        return reply\n')

texts[chat] = 'import asyncio\nimport time\nfrom harbor.llms.base import OutputLengthExceededError\nfrom harbor.llms.recovery import record_attempt\n' + texts[chat]
change(chat, '        self._model = model\n', '        self._model = model\n        self.attempts = []\n')
start = texts[chat].index('        llm_response: LLMResponse = await self._model.call(')
end = texts[chat].index('        # Track response chain', start)
old = texts[chat][start:end]
indented = ''.join('    '+line if line.strip() else line for line in old.splitlines(True))
new = ('        start = time.monotonic()\n        try:\n' + indented +
       '        except OutputLengthExceededError as exc:\n'
       '            reply = getattr(exc, "llm_response", None)\n'
       '            record_attempt(self, reply, time.monotonic()-start, "length", getattr(exc, "request_id", None))\n'
       '            raise\n'
       '        except BaseException as exc:\n'
       '            record_attempt(self, None, time.monotonic()-start, "cancelled" if isinstance(exc, asyncio.CancelledError) else "error")\n'
       '            raise\n'
       '        outcome = "thought_only_stop" if not llm_response.content.strip() and llm_response.reasoning_content else "completed"\n'
       '        record_attempt(self, llm_response, time.monotonic()-start, outcome, llm_response.response_id)\n\n')
change(chat, old, new)
start = texts[chat].index('        # Get token usage and cost from the LLM response')
end = texts[chat].index('        # Build assistant message', start)
texts[chat] = texts[chat][:start] + texts[chat][end:]

texts[agent] = 'from harbor.llms.recovery import RetryPrompt, bounded_query, timed_chat\n' + texts[agent]
start = texts[agent].index('    @retry(\n', texts[agent].index('    async def _check_proactive_summarization'))
end = texts[agent].index('        try:\n', start)
old = texts[agent][start:end]
signature = old[old.index('    async def _query_llm('):]
new = signature + '        return await bounded_query(self, self._query_llm_once, chat, prompt, original_instruction, session)\n\n'
new += signature.replace('_query_llm(', '_query_llm_once(')
new += '        call_kwargs = {k: v for k, v in self._llm_call_kwargs.items() if k != "lie_recovery"}\n'
change(agent, old, new)
# Both ordinary and context-recovery requests retain durations even on failure.
for prompt in ['prompt', 'summary_prompt']:
    block_start = texts[agent].index('start_time = time.time()', texts[agent].index('async def _query_llm_once'))
    line_start = texts[agent].rfind('\n', 0, block_start) + 1
    indent = texts[agent][line_start:block_start]
    block_end = texts[agent].index('self._api_request_times.append(request_time_ms)', block_start) + len('self._api_request_times.append(request_time_ms)')
    texts[agent] = texts[agent][:line_start] + indent + f'llm_response = await timed_chat(self, chat, {prompt}, call_kwargs)' + texts[agent][block_end:]
# Never execute a salvaged partial XML or JSON command from a length reply.
start = texts[agent].index('            # Try to salvage a valid response')
end = texts[agent].index('            # If we get here', start)
texts[agent] = texts[agent][:start] + texts[agent][end:]
change(agent, '            chat.messages.append({"role": "assistant", "content": truncated_response})',
       '            partial = {"role": "assistant", "content": truncated_response}\n'
       '            reply = getattr(e, "llm_response", None)\n'
       '            if chat._interleaved_thinking and reply and reply.reasoning_content:\n'
       '                partial["reasoning_content"] = reply.reasoning_content\n'
       '            chat.messages.append(partial)')
old = '''            return await self._query_llm(
                chat=chat,
                prompt=error_msg,
                original_instruction=original_instruction,
                session=session,
            )'''
change(agent, old, '            return RetryPrompt(error_msg)')
start = texts[agent].index('    async def _query_llm_once(')
end = texts[agent].index('    async def _handle_llm_interaction(', start)
texts[agent] = texts[agent][:start] + texts[agent][start:end].replace('**self._llm_call_kwargs', '**call_kwargs') + texts[agent][end:]
change(agent, '                "api_request_times_msec": self._api_request_times,',
       '                "api_request_times_msec": self._api_request_times,\n                "llm_attempts": self._chat.attempts,')

texts['llms/recovery.py'] = (here/'recovery.py').read_text()
patch, bindings = [], {}
for n, text in texts.items():
    ast.parse(text)
    dest = staged/n; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(text)
    before = original.get(n, '')
    patch.extend(difflib.unified_diff(before.splitlines(True), text.splitlines(True),
        fromfile='a/harbor/'+n if n in original else '/dev/null', tofile='b/harbor/'+n))
    bindings['harbor/'+n] = {'before_sha256': hashlib.sha256(before.encode()).hexdigest() if before else None,
                           'after_sha256': hashlib.sha256(text.encode()).hexdigest()}
(here/'harbor-0.20.0.patch').write_text(''.join(patch))
(here/'manifest.json').write_text(json.dumps({'schema':'synapse-lie.harbor-compat.v1',
    'harbor':'0.20.0','litellm':'1.103.2','source':'retained installed reference, not a new upstream version',
    'files':bindings},indent=2)+'\n')
print('Prepared optional Harbor patch; no installed source changed.')
