"""Discover Poppy companies with the Datalayer protocol SDK."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def discover_async(domain: str) -> DiscoveryResult:
    """Discover and verify a company's advertised Poppy interfaces."""
    if not isinstance(domain, str):
        raise DiscoveryError("invalid_domain", "Domain must be a string")
    try:
        async with DiscoveryClient(protocol_versions=("1.0", "0.4")) as client:
            company = await client.discover(domain)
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


def discover(domain: str) -> DiscoveryResult:
    """Synchronous discovery; async callers can use :func:`discover_async`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(discover_async(domain))
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(discover_async(domain))).result()
