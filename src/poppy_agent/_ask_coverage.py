"""Fail-closed task coverage gate for the bounded signed-out Ask flow."""

from .conversation import ProtocolError


async def check_ask_coverage(session):
    """Check coverage in this Session and return its ID for request-time binding.

    Exclusions are untrusted natural language; this flow cannot decide whether
    any apply.  The caller must verify the returned ID under the session lock
    immediately before sending each request and must not recover a changed
    Session automatically.
    """
    sid = session.sid
    document = session.company.document
    # Older draft declarations cannot be interpreted as the published coverage
    # format and must not be silently treated as an unrestricted company.
    if 'excluded_tasks' in document:
        raise ProtocolError('Unsupported task coverage declaration', code='coverage_required')
    coverage = await session.task_coverage()
    if session.sid != sid or session._coverage_sid != sid:
        raise ProtocolError('Session changed; check task coverage again', code='coverage_required')
    if coverage is None:
        if 'tasks' in document:
            raise ProtocolError('Task coverage is indeterminate', code='coverage_required')
    elif (not isinstance(coverage, dict)
          or not isinstance(coverage.get('excluded_tasks', []), list)
          or coverage.get('excluded_tasks', [])):
        raise ProtocolError('Task coverage requires review', code='coverage_required')
    return sid
