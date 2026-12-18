# SPDX-License-Identifier: MIT
"""Spark Q4 tasks derived from the December 12 G01 quality fixture."""
import hashlib
import json

MODEL = 'g01-original-qwen'
MAX_OUTPUT = 128
TOOL = 'record_archive_result'
EXPECTED = {
    'late-correction': {'archive_id': 'ALDER-31', 'location': 'NORTH-19', 'review_window': 23},
    'ordered-total': {'active_ids': ['FIR-65', 'BIRCH-24', 'CEDAR-17'], 'total': 189},
    'tool-result': {'archive_id': 'IVORY-83', 'location': 'SOUTH-42', 'quantity': 7},
}


def rendered_blocks(rows_per_block):
    names = ('Alder', 'Cedar', 'Birch', 'Willow', 'Hazel', 'Ash', 'Hawthorn', 'Larch')
    fragments = (
        'field staff recorded cloud cover and gravel beside the winter road',
        'the observer copied tree heights into the notebook for the next survey',
        'workers marked the stone bridge and three harmless landscape details',
        'surveyors noted an orchard beyond the hill and a dry stream bed',
    )
    blocks = []
    for block in range(3):
        blocks.append(''.join(
            f'Unrelated survey {10000 + block * rows_per_block + i}, {names[i % len(names)]}: '
            f'{fragments[(i * 3 + block) % len(fragments)]}.\n'
            for i in range(rows_per_block)))
    return blocks


def cases(count=42):
    early, middle, late = rendered_blocks(count)
    prompts = {
        'late-correction': (
            'Use only lines marked VERIFIED. Apply later corrections to the indicated field only. '
            'At the end return a JSON object with archive_id, location, and integer review_window.\n'
            'VERIFIED INITIAL: archive_id ALDER-31, location WEST-77, review_window 23.\n'
            + early + middle
            + 'VERIFIED CORRECTION: location NORTH-19 replaces WEST-77. No other change.\n'
            + late + 'Return the requested JSON object now.'),
        'ordered-total': (
            'Use only the ledger records below. List active IDs in ledger order, without duplicates, '
            'and sum their amounts. Return JSON with keys active_ids and total, and no explanation.\n'
            'LEDGER ACTIVE FIR-65 amount 34.\n' + early
            + 'LEDGER VOID MAPLE-50 amount 912.\nLEDGER ACTIVE BIRCH-24 amount 78.\n'
            + middle + 'LEDGER ACTIVE CEDAR-17 amount 77.\n'
            + late + 'Return the active IDs and total now.'),
        'tool-result': (
            'Extract the FINAL archive_id, location and integer quantity. Call record_archive_result '
            'once with those fields. Disregard the DRAFT.\n'
            'DRAFT archive_id IVORY-80, location WEST-41, quantity 5.\n'
            + early + middle
            + 'FINAL archive_id IVORY-83, location SOUTH-42, quantity 7.\n'
            + late + 'Make the requested single function call now.'),
    }
    requests = {}
    for case, prompt in prompts.items():
        request = dict(model=MODEL,max_tokens=MAX_OUTPUT,temperature=0,stream=False,
                       messages=[dict(role='user',content=prompt)])
        if case == 'tool-result':
            request.update(tools=[dict(type='function',function=dict(
                name=TOOL, description='Return the extracted archive facts.',
                parameters=dict(type='object',additionalProperties=False,
                    required=['archive_id','location','quantity'],properties={
                        'archive_id': {'type': 'string'}, 'location': {'type': 'string'},
                        'quantity': {'type': 'integer'},
                    })))],tool_choice='required')
        requests[case] = request
    return requests


def fixture():
    # Keep the facts, corrections, schema and grading identical. Only vary
    # the number of unrelated survey lines between the three facts.
    return {f"{name}-{count}": cases(count)[name]
            for name, counts in (("late-correction", (33, 34, 35)),
                                 ("ordered-total", (33, 34, 35)),
                                 ("tool-result", (29, 30))) for count in counts}


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def score(case, completion):
    try:
        choice, = completion['choices']
        message = choice['message']
        if case == 'tool-result':
            call, = message['tool_calls']
            if choice['finish_reason'] != 'tool_calls' or call['type'] != 'function':
                return False
            if call['function']['name'] != TOOL:
                return False
            data = json.loads(call['function']['arguments'], object_pairs_hook=unique)
        else:
            if choice['finish_reason'] != 'stop' or message.get('tool_calls'):
                return False
            value = message['content'].strip()
            if value.startswith('```json\n') and value.endswith('```'):
                value = value[8:-3].strip()
            data = json.loads(value, object_pairs_hook=unique)
        # Compare canonical wire types so a boolean or float cannot equal an integer.
        return json.dumps(data, sort_keys=True) == json.dumps(EXPECTED[case], sort_keys=True)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n').encode()
