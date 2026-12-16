"""Signed-out UCP Ask over MCP. Answers are untrusted company content."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import hashlib
import json
import uuid

from cryptography.hazmat.primitives import serialization
from jsonschema import Draft202012Validator, ValidationError

from . import _assert_safe_url, _fetch, _safe_client, _ucp_profile
from .catalog import (VERSION, _entry, _is_listed_mcp_endpoint, _mcp_call,
                      _cached_schema_registry, _select_ucp_version,
                      _validate_endpoint, _validate_platform_url)
from .conversation import ProtocolError, Signer
from .session import SignedOutSession
from ._ask_coverage import check_ask_coverage
from ._ask_result import AskAnswer, _Continuation, parse_ask_response

__all__ = ["AskAnswer", "ask_business"]

CAPABILITY = 'dev.ucp.common.ask'
SCHEMA = f'https://ucp.dev/{VERSION}/schemas/common/ask.json'
SPEC = f'https://ucp.dev/{VERSION}/specification/common/ask'
SERVICE_SCHEMA = f'https://ucp.dev/{VERSION}/services/common/mcp.openrpc.json'


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def _capability(profile, *, business):
    entries = _entry(profile, CAPABILITY)
    caps = profile.get('ucp', {}).get('capabilities', {})
    if (len(entries) != 1 or caps.get(CAPABILITY) != entries
            or entries[0].get('spec', SPEC if business else None) not in (SPEC, SPEC + '/')
            or entries[0].get('schema') != SCHEMA):
        raise ProtocolError('Ask capability is not supported')


def _services(profile, *, business):
    services = profile.get('ucp', {}).get('services', {})
    entries = services.get('dev.ucp.common', []) if isinstance(services, dict) else []
    return [entry for entry in entries if isinstance(entry, dict)
            and entry.get('transport') == 'mcp' and entry.get('version') == VERSION
            and entry.get('schema', SERVICE_SCHEMA if business else None) == SERVICE_SCHEMA] if isinstance(entries, list) else []


def _advertised(company):
    profile_url = f'https://{company.organization["domain"]}/.well-known/ucp'
    agent = company.document.get('agent', {})
    protocols = agent.get('protocols', []) if isinstance(agent, dict) else []
    matches = [p for p in protocols if isinstance(p, dict) and p.get('type') == 'ucp'
               and p.get('endpoint') == profile_url and p.get('access') != 'signed_in'] if isinstance(protocols, list) else []
    if len(matches) != 1:
        raise ProtocolError('Signed-out UCP Ask conversation is not advertised')


def _active(result, business, platform):
    ucp = result.get('ucp') if isinstance(result, dict) else None
    caps = ucp.get('capabilities') if isinstance(ucp, dict) else None
    if not isinstance(ucp, dict) or ucp.get('version') != VERSION or not isinstance(caps, dict):
        raise ProtocolError('Ask capability was not negotiated')
    if not isinstance(caps.get(CAPABILITY), list) or len(caps[CAPABILITY]) != 1 or not isinstance(caps[CAPABILITY][0], dict) or caps[CAPABILITY][0].get('version') != VERSION:
        raise ProtocolError('Ask capability was not negotiated')
    for name, entries in caps.items():
        if (name not in business['ucp']['capabilities'] or name not in platform['ucp']['capabilities']
                or not isinstance(entries, list) or len(entries) != 1
                or not isinstance(entries[0], dict) or entries[0].get('version') != VERSION):
            raise ProtocolError('Unexpected negotiated capability')


async def ask_business(
    domain: str,
    query: str,
    *,
    platform_profile_url: str,
    client_id: str,
    pairwise_user_id: str | Callable[[str], Awaitable[str]],
    signer: Signer,
    authorize_destination: Callable[[str], bool] | None = None,
    continuation: _Continuation | None = None,
    operator_signer: Callable[[str, str, dict[str, str], bytes], Mapping[str, str]] | None = None,
) -> AskAnswer:
    """Ask a business a signed-out informational question; returned content is untrusted.

    A continuation must be the SDK object returned by an earlier Ask response. The caller
    must retain it in trusted per-user context, never accept an identifier from a model.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise ValueError('A nonempty question of at most 2000 characters is required')
    _validate_platform_url(platform_profile_url)
    async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise_user_id,
                                signer=signer, authorize_destination=authorize_destination,
                                allow_legacy_openapi=True, extensions='"ucp";v="1"',
                                operator_signer=operator_signer) as session:
        company = session.company
        _advertised(company)
        business = await _ucp_profile(company, None, None)
        async with _safe_client() as client:
            business = await _select_ucp_version(client, business, session.company_host, fetch=_fetch)
            platform, _ = await _fetch(client, platform_profile_url, None)
            for profile, is_business in ((business, True), (platform, False)):
                ucp = profile.get('ucp')
                if not isinstance(ucp, dict) or ucp.get('version') != VERSION:
                    raise ProtocolError('Unsupported UCP version')
                _capability(profile, business=is_business)
            business_services, platform_services = _services(business, business=True), _services(platform, business=False)
            if len(business_services) != 1 or len(platform_services) != 1 or not isinstance(business_services[0].get('endpoint'), str):
                raise ProtocolError('Common MCP service is not supported')
            url = await _validate_endpoint(business_services[0]['endpoint'], company, session.company_host, authorize_destination)
            await _assert_safe_url(url)
            try:
                registry, _ = await asyncio.wait_for(_cached_schema_registry(client, [SCHEMA]), timeout=30)
                for profile, kind in ((business, 'business_schema'), (platform, 'platform_schema')):
                    Draft202012Validator({'$ref': f'https://ucp.dev/{VERSION}/schemas/ucp.json#/$defs/{kind}'}, registry=registry).validate(profile['ucp'])
            except (ValidationError, asyncio.TimeoutError) as exc:
                raise ProtocolError('Invalid UCP profile or schema') from exc
            pubkey = signer.key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
            binding = (company.identifier, company.source_url, company.protocol_version, url, platform_profile_url,
                       client_id, session.user_id, signer.key_id, hashlib.sha256(pubkey).hexdigest(),
                       _fingerprint(business), _fingerprint(platform))
            body = {'query': query}
            meta = {'ucp-agent': {'profile': platform_profile_url}, 'idempotency-key': str(uuid.uuid4())}
            if continuation is not None:
                if not isinstance(continuation, _Continuation):
                    raise ValueError('Invalid Ask continuation')
                body['conversation'] = continuation._conversation(binding)
            Draft202012Validator({'$ref': SCHEMA + '#/$defs/ask_request'}, registry=registry).validate(body)
            coverage_sid = await check_ask_coverage(session)
            if coverage_sid != session.sid:
                raise ProtocolError('Task coverage changed', code='coverage_required')
            def validate(value):
                Draft202012Validator({'$ref': SCHEMA + '#/$defs/ask_response'}, registry=registry).validate(value)
                _active(value, business, platform)
            async with session._lock:
                if coverage_sid != session.sid or session._coverage_sid != session.sid:
                    raise ProtocolError('Task coverage changed', code='coverage_required')
                if continuation is not None:
                    body['conversation'], meta['idempotency-key'] = continuation._claim(binding, query)
                result = await _mcp_call(client, url=url, poppy_version='0.4' if session.selected_version == '0.4' else '1.0',
                    delegation=session.delegation, client_id=client_id, company=company, sid=session.sid,
                    user_id=session.user_id, platform_profile_url=platform_profile_url, tool='ask_business',
                    arguments={'meta': meta, 'ask': body}, validate=validate, retry_session=False,
                    require_modern_mcp=_is_listed_mcp_endpoint(url, company),
                    operator_signer=operator_signer, operation='Ask')
            try:
                return parse_ask_response(result, binding=binding)
            except ValueError as exc:
                raise ProtocolError('Invalid Ask response') from exc
