"""Discover Poppy companies with the Datalayer protocol SDK."""

import asyncio
import httpx
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Callable

from reactor import PluginManifest
from personal_agent_protocol.reactor import (
    URL_SAFETY_POLICIES, PublicUrlSafetyPolicy, build_pap_reactor,
)
from personal_agent_protocol.errors import DiscoveryError as UpstreamDiscoveryError

from personal_agent_protocol import DiscoveryClient
from personal_agent_protocol.errors import PersonalAgentProtocolError


class DiscoveryError(Exception):
    """A safe error from discovery; ``code`` is suitable for programmatic use."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class DiscoveryResult:
    input_domain: str
    source_url: str
    protocol_version: str
    organization: dict[str, Any]
    interfaces: dict[str, Any]
    document: dict[str, Any]
    document_source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _AuthorizationPolicy:
    def __init__(self, authorize_url: Callable[[str], bool]):
        self.authorize_url = authorize_url
        self.public = PublicUrlSafetyPolicy()

    async def assert_safe(self, url: str):
        approved = await self.public.assert_safe(url)
        try:
            allowed = await asyncio.to_thread(self.authorize_url, url)
        except Exception as exc:
            raise UpstreamDiscoveryError("url_not_authorized", "URL authorization failed") from exc
        if allowed is not True:
            raise UpstreamDiscoveryError("url_not_authorized", "URL was not authorized")
        return approved


class _PolicyPlugin:
    def __init__(self, authorize_url: Callable[[str], bool]):
        self.policy = _AuthorizationPolicy(authorize_url)

    def provide_contributions(self, contributions):
        contributions.contribute(URL_SAFETY_POLICIES, self.policy,
                                 contribution_id="caller-authorization", order=1)


async def discover_async(domain: str, *, authorize_url: Callable[[str], bool] | None = None, user_agent: str | None = None) -> DiscoveryResult:
    """Discover and verify a company's advertised Poppy interfaces."""
    if not isinstance(domain, str):
        raise DiscoveryError("invalid_domain", "Domain must be a string")
    try:
        if authorize_url is None and user_agent is None:
            async with DiscoveryClient(protocol_versions=("1.0", "0.4")) as client:
                company = await client.discover(domain)
        else:
            http = httpx.AsyncClient(headers={"User-Agent": user_agent} if user_agent else {}, trust_env=False)
            plugins = [] if authorize_url is None else [(
                PluginManifest(name="poppy-agent-policy", version="1"),
                _PolicyPlugin(authorize_url),
            )]
            reactor, _ = build_pap_reactor(http_client=http, plugins=plugins)
            try:
                client = DiscoveryClient(reactor=reactor, protocol_versions=("1.0", "0.4"))
                company = await client.discover(domain)
            finally:
                reactor.stop()
                if http is not None:
                    await http.aclose()
        document = company.document.model_dump(mode="json", exclude_unset=True)
        return DiscoveryResult(
            input_domain=domain,
            source_url=company.discovery_url,
            protocol_version=company.protocol_version,
            organization=document["organization"],
            interfaces={key: document[key] for key in ("agent", "apis", "web") if key in document},
            document=document,
        )
    except PersonalAgentProtocolError as exc:
        raise DiscoveryError(exc.code, exc.message) from exc


def discover(domain: str, *, authorize_url: Callable[[str], bool] | None = None, user_agent: str | None = None) -> DiscoveryResult:
    """Synchronous discovery; async callers can use :func:`discover_async`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(discover_async(domain, authorize_url=authorize_url, user_agent=user_agent))
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(discover_async(domain, authorize_url=authorize_url, user_agent=user_agent))).result()
