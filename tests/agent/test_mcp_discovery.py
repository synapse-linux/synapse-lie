# SPDX-License-Identifier: MIT
"""Observe C discovery freshness and catalog/watch capability transitions."""
import json
from pathlib import Path
import tempfile

from mcp_live_fixture import Service
from test_mcp_cache import Client, configure, item, wire, URI
from test_mcp_registry import Case, eventually

ALL = {'tools': {'listChanged': True}, 'resources': {'listChanged': True, 'subscribe': True},
       'prompts': {'listChanged': True}}


def expired(client):
    return eventually(lambda: not client.command({'poll': True})['report']['peers'][0]['discovery_fresh'])


def update(case, **options):
    case.write_config(mode='normal', data=True, revision=1, ttl_ms=60000, discovery_ttl_ms=0, **options)


with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-discovery-') as directory:
    root = Path(directory)
    for transport in ('stdio', 'http'):
        case = Case(root/transport, transport, service_factory=Service)
        client = None
        try:
            configure(case, discovery_ttl_ms=500)
            client = Client(case)
            starts = (case.root/'starts.jsonl').read_text()
            generation = client.opened['report']['generation']
            alias = next(t['function']['name'] for t in client.opened['tools'] if t['function']['name'].endswith('_echo'))
            assert len(wire(case, 'server/discover')) == len(wire(case, 'subscriptions/listen')) == 1
            assert client.command({'refresh': True})['status'] == 0
            assert len(wire(case, 'server/discover')) == 1
            expired(client)
            assert len(wire(case, 'server/discover')) == 1  # Expiry never polls upstream.
            same = client.command({'refresh': True})
            assert same['status'] == 0 and same['report']['generation'] == generation, same
            assert len(wire(case, 'server/discover')) == 2
            assert len(wire(case, 'subscriptions/listen')) == 1
            expired(client)

            update(case, capabilities={'prompts': {}})
            removed = client.command({'refresh': True})
            assert removed['status'] == 0 and removed['report']['generation'] != generation, removed
            assert removed['tools'] == [] and removed['data']['servers'][0]['resources'] == [], removed
            assert removed['report']['peers'][0]['capabilities'] == {'tools': False, 'resources': False, 'prompts': True}
            assert len(wire(case, 'subscriptions/listen')) == 2
            before = len(wire(case))
            assert client.read()['status'] == -1
            assert len(wire(case)) == before
            assert client.command({'call': alias, 'arguments': {'text': 'retired capability'}})['status'] == -1
            assert not case.calls()
            retired = removed['report']['generation']

            # A failed candidate must expose none of its new capabilities/catalogs.
            update(case, capabilities=ALL, data_mode='catalog-cycle')
            failed = client.command({'refresh': True})
            assert failed['status'] == -1 and failed['report']['alive'] and not failed['report']['ready'], failed
            assert failed['report']['generation'] == retired and 'data' not in failed
            update(case, capabilities=ALL)
            restored = client.command({'refresh': True})
            assert restored['status'] == 0 and restored['report']['generation'] == generation, restored
            assert any(t['function']['name'] == alias for t in restored['tools'])
            assert len(wire(case, 'subscriptions/listen')) == 3
            assert item(client.read(), 'peer')['result']['contents'][0]['uri'] == URI
            assert len(wire(case, 'initialize')) == 0
            assert (case.root/'starts.jsonl').read_text() == starts

            for bad in ({'capabilities': {'tools': {'listChanged': 'yes'}}},
                        {'capabilities': {'resources': {'subscribe': 1}}},
                        {'capabilities': {'tools': None}}, {'capabilities': []},
                        {'discovery_scope': 'shared'}, {'discovery_scope': None},
                        {'discovery_ttl_ms': None}, {'discovery_ttl_ms': True},
                        {'discovery_ttl_ms': '30'}, {'discovery_ttl_ms': .5},
                        {'supported_versions': ['2025-11-25']}, {'supported_versions': [5]},
                        {'discovery_result_type': 'input_required'},
                        {'discovery_result_type': None},
                        {'server_info': {'name': 'incomplete'}}, {'server_info': None},
                        {'discovery_instructions': 12}, {'discovery_error': -32022}):
                options = {'discovery_ttl_ms': 0, **bad}
                case.write_config(mode='normal', data=True, revision=1, ttl_ms=60000, **options)
                count = len(wire(case, 'tools/list'))
                failed = client.command({'refresh': True})
                if 'discovery_result_type' in bad and bad['discovery_result_type'] is None:
                    assert failed['status'] == -1 and not failed['report']['alive'], failed
                    assert len(wire(case, 'tools/list')) == count
                    client.close()
                    client = None
                    update(case)
                    client = Client(case)  # Explicit reopen after an invalid RPC result profile.
                    assert client.opened['report']['generation'] == generation
                    continue
                assert failed['status'] == -1 and failed['report']['alive'], (bad, failed)
                assert failed['report']['generation'] == generation and not failed['report']['ready'], (bad, failed)
                assert len(wire(case, 'tools/list')) == count, bad
                assert not wire(case, 'initialize') and not case.calls(), bad
                update(case)
                assert client.command({'refresh': True})['status'] == 0

            count = len(wire(case, 'server/discover'))
            cancelled = client.command({'refresh': True, 'cancel': True})
            assert cancelled['status'] == -1 and cancelled['report']['alive'] and not cancelled['report']['ready'], cancelled
            assert len(wire(case, 'server/discover')) == count
            assert client.command({'refresh': True})['status'] == 0

            # TTL changes and self-reported identity/instructions do not grant tools
            # or change an otherwise identical capability/descriptor contract.
            for ttl in (0, -8, None):
                options = {'discovery_ttl_ms': ttl} if ttl is not None else {'omit_discovery_ttlMs': True}
                case.write_config(mode='normal', data=True, revision=1, ttl_ms=60000,
                                  server_info={'name': 'different label', 'version': '9'},
                                  discovery_instructions='UNTRUSTED_REMOTE_INSTRUCTIONS', **options)
                count = len(wire(case, 'server/discover'))
                for _ in range(2):
                    result = client.command({'refresh': True})
                    assert result['status'] == 0 and result['report']['generation'] == generation, result
                    assert not result['report']['peers'][0]['discovery_fresh']
                assert len(wire(case, 'server/discover')) == count+2
            assert not case.requests and not case.calls()
        finally:
            if client:
                client.close()
            case.close()

    # Legacy initialization belongs to its live connection, never a TTL timer.
    case = Case(root/'legacy', 'stdio', '2025-11-25', service_factory=Service)
    client = None
    try:
        configure(case)
        case.write_config(mode='normal', data=True, revision=1, ttl_ms=0)
        client = Client(case)
        for _ in range(3):
            assert client.command({'refresh': True})['status'] == 0
        assert len(wire(case, 'initialize')) == 1 and not wire(case, 'server/discover')
    finally:
        if client:
            client.close()
        case.close()

    first = Case(root/'atomic-first', 'http', service_factory=Service)
    second = Case(root/'atomic-second', 'http', service_factory=Service)
    client = None
    try:
        configure(first, discovery_ttl_ms=0)
        configure(second, discovery_ttl_ms=0)
        first.profile_value['servers'].append(second.peer('two'))
        first.save_profile()
        client = Client(first)
        generation = client.opened['report']['generation']
        update(first, capabilities={'tools': {}})
        update(second, supported_versions=['2025-11-25'])
        failed = client.command({'refresh': True})
        assert failed['status'] == -1 and failed['report']['generation'] == generation and 'data' not in failed
        assert all(p['capabilities'] == {'tools': True, 'resources': True, 'prompts': True}
                   for p in failed['report']['peers'])
        update(second)
        committed = client.command({'refresh': True})
        assert committed['status'] == 0 and committed['report']['generation'] != generation, committed
        assert committed['report']['peers'][0]['capabilities'] == {'tools': True, 'resources': False, 'prompts': False}
        assert committed['report']['peers'][1]['capabilities'] == {'tools': True, 'resources': True, 'prompts': True}
        assert all(not wire(case, 'initialize') and not case.calls() for case in (first, second))
    finally:
        if client:
            client.close()
        first.close()
        second.close()

print('C MCP discovery passed: receipt TTL without polling, fixed era/credentials/owner, atomic capability/catalog transitions, watch retirement/replacement, malformed candidates, cancellation and no tool replay; independent CPU peers only.')
