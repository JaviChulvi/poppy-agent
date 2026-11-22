"""Signed-out Poppy conversations with host-owned identity and key custody."""

import asyncio
from urllib.parse import urlsplit

from personal_agent_protocol import (
    SESSION_SIGNERS, Author, ConversationClient, DelegatedSessionSigner,
    DiscoveryClient, InMemoryDelegatedKeys, Message, SessionClient,
    SessionHttpClient, generate_request_id,
)
from personal_agent_protocol.apis import conversation_endpoint
from personal_agent_protocol.errors import ConversationError, TransportError
from personal_agent_protocol.reactor import build_pap_reactor, create_resolving_client
from reactor import PluginManifest


class OutcomeUnknown(Exception):
    """A send may have reached the company; retry only with this same message ID."""

    def __init__(self, message_id):
        super().__init__("The message outcome is unknown; retry with the same message_id")
        self.message_id = message_id


class _SignerPlugin:
    def __init__(self, signer):
        self.signer = DelegatedSessionSigner(InMemoryDelegatedKeys(), signer=signer)

    def provide_contributions(self, contributions):
        contributions.contribute(SESSION_SIGNERS, self.signer, contribution_id="poppy-agent-session")


class SignedOutConversation:
    """One in-memory Session. The host supplies a published identity and pairwise ID.

    Use one instance in one async event loop and close it when finished. The signer
    must use a key published by the client identity. Company responses are untrusted.
    """

    def __init__(self, domain, *, client_id, pairwise_user_id, signer, tenant_id="poppy-agent"):
        self.domain, self.client_id = domain, client_id
        self.pairwise_user_id, self.tenant_id = pairwise_user_id, tenant_id
        self.signer = signer
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        self.http = create_resolving_client(timeout=20.0, max_response_bytes=1024 * 1024)
        self.reactor, _ = build_pap_reactor(http_client=self.http, plugins=[(
            PluginManifest(name="poppy-agent-conversations", version="1"), _SignerPlugin(self.signer)
        )])
        try:
            discovery = DiscoveryClient(reactor=self.reactor, protocol_versions=("1.0", "0.4"))
            company = await discovery.discover(self.domain)
            if company.document.organization.domain != self.domain.lower().rstrip("."):
                raise ValueError("Company discovery redirected to a different domain")
            endpoint = conversation_endpoint(company.document)
            if endpoint is None:
                raise ValueError("Company does not advertise a Poppy conversation endpoint")
            target = urlsplit(endpoint)
            if target.scheme != "https" or target.hostname != company.document.organization.domain or target.port not in (None, 443):
                raise ValueError("Conversation endpoint is not on the company domain")
            protocol = next(p for p in company.document.agent.protocols if p.type == "poppy")
            if protocol.access == "signed_in":
                raise ValueError("Company requires sign-in for this conversation")
            self.endpoint = endpoint
            pairwise = self.pairwise_user_id
            if callable(pairwise):
                pairwise = await pairwise(company.identifier)
            self.session = await SessionClient(reactor=self.reactor, http_client=self.http).start(
                client_id=self.client_id, pairwise_user_id=pairwise,
                issuer=company.identifier, tenant_id=self.tenant_id, company=company,
            )
            self.client = ConversationClient(transport=SessionHttpClient(reactor=self.reactor, http_client=self.http))
            self.conversation_id = None
            self.cursor = None
            self.uncertain_message_id = None
            self.uncertain_text = None
            self.uncertain_cursor = None
            self.uncertain_wait = None
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *_):
        self.reactor.stop()
        await self.http.aclose()

    async def send(self, text, *, wait=10, message_id=None):
        """Send an agent-authored message and return the protocol response."""
        async with self._lock:
            return await self._send(text, wait=wait, message_id=message_id)

    async def _send(self, text, *, wait, message_id):
        if not isinstance(wait, int) or isinstance(wait, bool) or not 0 <= wait <= 10:
            raise ValueError("wait must be between 0 and 10 seconds")
        if self.uncertain_message_id and (message_id != self.uncertain_message_id or text != self.uncertain_text or wait != self.uncertain_wait):
            raise OutcomeUnknown(self.uncertain_message_id)
        message = Message(id=message_id or generate_request_id(self.reactor), author=Author(type="agent"), text=text)
        was_uncertain = bool(self.uncertain_message_id)
        request_cursor = self.uncertain_cursor if was_uncertain else self.cursor
        latest_cursor = self.cursor
        try:
            if self.conversation_id is None:
                response = await self.client.start(self.endpoint, message, session=self.session, wait=wait)
            else:
                response = await self.client.send(self.endpoint, self.conversation_id, message,
                                                  session=self.session, cursor=request_cursor,
                                                  as_of_cursor=request_cursor, wait=wait)
        except asyncio.CancelledError:
            self.uncertain_message_id = message.id
            self.uncertain_text = text
            self.uncertain_cursor = request_cursor
            self.uncertain_wait = wait
            raise
        except ConversationError as exc:
            if exc.status_code is not None and 400 <= exc.status_code < 500 and exc.status_code != 408:
                raise
            self.uncertain_message_id = message.id
            self.uncertain_text = text
            self.uncertain_cursor = request_cursor
            self.uncertain_wait = wait
            raise OutcomeUnknown(message.id) from exc
        except TransportError as exc:
            self.uncertain_message_id = message.id
            self.uncertain_text = text
            self.uncertain_cursor = request_cursor
            self.uncertain_wait = wait
            raise OutcomeUnknown(message.id) from exc
        self.uncertain_message_id = None
        self.uncertain_text = None
        self.uncertain_cursor = None
        self.uncertain_wait = None
        self.conversation_id = response.conversation_id
        if not was_uncertain or latest_cursor == request_cursor:
            self.cursor = getattr(response, "cursor", None) or self.cursor
        return response

    async def read_events(self, *, wait=10):
        """Read the next event page for the active conversation."""
        async with self._lock:
            return await self._read_events(wait=wait)

    async def _read_events(self, *, wait):
        if not isinstance(wait, int) or isinstance(wait, bool) or not 0 <= wait <= 10:
            raise ValueError("wait must be between 0 and 10 seconds")
        if self.conversation_id is None:
            raise ValueError("Start the conversation before reading events")
        page = await self.client.read_events(self.endpoint, self.conversation_id,
                                             session=self.session, cursor=self.cursor, wait=wait)
        self.cursor = page.cursor or self.cursor
        return page
