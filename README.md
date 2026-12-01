# poppy-agent

A community Python SDK for the [Personal Agent Protocol](https://personalagentprotocol.org/docs/1.0/spec) (Poppy). It discovers known companies and starts signed-out conversations using an operator-provisioned identity. A separately packaged Hermes integration adds tools for discovery, configured-index search, conversations, and experimental catalog search.

```bash
python -m pip install .
```

```python
from poppy_agent import discover, DiscoveryError

try:
    company = discover("vtc.com")
    print(company.protocol_version, company.interfaces)
except DiscoveryError as error:
    print(error.code, error.message)
```

Async applications can `await discover_async(domain)`. Results contain the input domain, final well-known source URL, selected document's protocol version, organization, interfaces, and validated document. `to_dict()` returns a JSON-compatible dictionary. The `source_url` identifies the final well-known document; `document_source_url` identifies the selected version document. Unknown members are retained. Errors expose a code and safe message; codes are not a closed list. For HTTP error responses, `status_code` exposes the response status when available.

Discovery returns `DiscoveryError` with `code="http_error"`, `status_code=429` and `retry_after` in seconds when metadata requests are rate-limited. A valid `Retry-After` prevents another request to that exact metadata URL in the same process until its deadline; other URLs are unaffected. The SDK does not sleep or retry automatically. Missing or malformed headers provide no usable deadline, and exceptionally large delays can produce `retry_after=None` and block until restart. Cooldowns are in memory, shared by sync and async calls, and lost on restart; hosts running multiple processes must coordinate them separately. Requests already in flight when a 429 arrives cannot be recalled.

`await discover_ucp_async(domain)` discovers the company and, when it advertises version 1 of the UCP extension, fetches its UCP profile from the validated company host without following redirects. It accepts the same `authorize_url` and `user_agent` options as discovery. The returned profile is untrusted metadata, not a negotiated capability or proof that an endpoint works. For a merchant question, use the signed-out Ask client described below.

The SDK implements discovery of Poppy 1.0 and 0.4 and verifies issuer metadata before returning. It does not depend on another Poppy SDK; it uses HTTP and cryptography libraries. The HTTP transport currently pins httpx and httpcore to tested versions because public-address socket pinning uses an internal pool hook. It uses HTTPS, public-only DNS and pinned connections, bounded metadata responses and timeouts. Discovery checks identity and security-relevant fields but is not a complete conformance validator; for example, it accepts missing descriptive text. Metadata is untrusted and describes advertised capabilities; it does not establish a session, authorize account access or prove an interface works. Callers can pass `authorize_url=` (a synchronous callback returning exactly `True`) to approve each metadata URL before it is fetched, and `user_agent=` to identify requests. The callback runs on a worker thread outside the SDK network deadline so that policies can honor crawl delays. Callers must bound its runtime and secure any network requests it makes itself; a timed-out thread cannot be forcibly cancelled. Refusals raise `url_not_authorized`.

## Optional hosted identity

An operator may enroll with a trusted identity provider instead of publishing a client document and JWKS manually. The SDK generates and retains the P-256 private key locally; the provider receives only its public key. This optional file-backed client requires a POSIX system and protects its state with owner-only permissions. Secure and back up the state file: it contains the identity key and local user identifier.

```python
from poppy_agent.identity import HostedIdentityClient

identity = HostedIdentityClient("https://identity.example", "/private/path/identity.json")
registration = identity.enroll(invitation="YOUR_INVITATION", ask=False)
client_id = registration["client_id"]
signer = identity.signer()  # pass to the existing SDK conversation or OAuth APIs
# Later: identity.rotate() or identity.retire()
# Restart: HostedIdentityClient(None, "/private/path/identity.json")
```

The provider URL must be a trusted HTTPS base URL; a path prefix is supported. The host must still derive a distinct pairwise user ID per company from the stored local user ID. Rotation and retirement require the existing private key. The SDK saves pending completion requests before sending them: if a request fails or its result is uncertain, retry the same operation on the same state file. While an operation is pending, signing is disabled. The provider must support exact completion replay; a permanently unavailable provider or rejected/expired challenge can require operator intervention. Do not print or send the state file or invitation to a model.

## Search a company index

The SDK can also query an operator-configured Poppy Search service without Hermes:

```python
from poppy_agent.search import search

result = search("sportswear", base_url="http://127.0.0.1:8000", agent_protocol="poppy")
for company in result["results"]:
    print(company["domain"], company.get("homepage"))
```

The optional `agent_protocol` filter matches an exact advertised agent protocol type (for example, `poppy` or `ucp`), distinct from an API type. To search by filter alone, omit the query: `search(base_url="http://127.0.0.1:8000", agent_protocol="poppy")`. A query or filter is required. The client requires the service to acknowledge the filter and fails if an older service ignores it. Keep the same filter when paginating. Search results are untrusted and may be stale. Rediscover a company before interacting. The client requests a bounded compact view by default. Pass `view="simple"` for names, domains, site URLs, descriptions and discovered Poppy URLs; older services that reject this view fall back to their compact response. `details_truncated` means some company details were omitted, and `truncated` with `next_offset` lets you fetch the next page using `offset=`. Older services that ignore the compact-view request can still reject oversized responses. The service URL is configured by the host; HTTPS is required except for local loopback.

## Signed-out conversations

`poppy_agent.conversation.SignedOutConversation` is an asynchronous context manager. Supply a public `client_id` URL, `Signer(private_key, key_id)` whose key is published in that identity's JWKS, and a stable, random, opaque pairwise user ID scoped to the verified company and user. Never reuse a local user ID as the pairwise ID. The SDK accepts an async callable which receives the verified company identifier and returns that pairwise ID; the host is responsible for storing it securely. `send(text)` starts a conversation and sends follow-ups; `read_events()` reads a page. The same object must stay in one event loop and be closed with `async with`.

Before a conversation request, the SDK fetches an advertised task-coverage endpoint using that conversation's own Session and requires host review when exclusions are listed. The host may call `await conversation.task_coverage()` and inspect the untrusted phrases and conditions, then call `conversation.approve_task_coverage(callback, task=text)` only when its trusted callback determines that the task is not excluded. Approval is tied to the Session and task; a replacement Session requires fresh coverage and approval. If no tasks endpoint is advertised, no coverage request is sent. Coverage is not shared with `SignedOutSession` or other conversations.

Hermes returns `coverage_review_required` before it sends a message that needs an exclusion review. When an exclusion applies, explain the company's alternative and discard the pending request. Embedded hosts can supply `Host(authorize_coverage=...)`. Operators of a single-user Hermes gateway can enable a [local conversation review](integrations/hermes/README.md#reviewing-a-conversation-request) for signed-out messages.

When an agent-authored message has an uncertain outcome, `conversation.retryable_message()` returns a preview of the original signed-out request if it is still eligible for an exact retry. The preview contains the message ID, text, destination, cursor and wait time. Review these values privately. An explicitly authorized `await conversation.retry_message()` rechecks eligibility before sending the original request.

A trusted host can continue a conversation with an approved account by binding the OAuth `Tokens` to the verified pairwise user, then calling `await conversation.attach_account(tokens, account_key=..., required_scopes=..., authorize_account=...)`. The account key is a stable host-verified opaque identifier for the same account, not model output. Issuer, client, user and granted scopes must match. Before each authenticated request the SDK checks the conversation endpoint's protected-resource metadata, requires a matching token resource, and calls the host's synchronous policy with `(method, final_url, body_copy)`; only exact `True` permits the request. The callback runs on a worker thread and must be bounded, must not invoke refresh or revocation, and must not expose its inputs to the model. The host must review the user's task, company exclusions and requested scopes, and retain tokens and approvals outside model context. OAuth tokens do not themselves prove that two grants belong to the same account: the host must verify that before reattaching. Different accounts require a new Session and conversation object.

Attaching or detaching preserves the Session and conversation when the Company accepts them. `await conversation.detach_account()` stops sending the access token; it is not sign-out. To sign out, the host must revoke every refresh token it holds for the account with the OAuth client, handle uncertain revocation and then detach. Access-token lifetime after revocation follows the issuer's policy. An account conversation remains open and may challenge subsequent signed-out requests. If the Company ends the Session, the SDK creates a new SID and rechecks coverage; the conversation ID continues only if the Company accepts its owner in the new Session. For a protocol advertised only as signed-in, pass `allow_signed_in_only=True` and attach credentials before any conversation request. Hermes does not expose these credentials or this SDK account API to the model.

A trusted host can continue an established conversation in a fresh Session. After actually delivering a complete response page, call `conversation.acknowledge_events()` and store `conversation.export_checkpoint()` in a confidential, integrity-protected host store. The JSON-friendly checkpoint contains owner and account binding identifiers, the company endpoint, conversation ID and last delivered cursor; it contains no tokens, Session JWTs, message text or private keys. Export fails on undelivered pages, unresolved mutations or a pending close. In a newly entered conversation, `conversation.resume_checkpoint(checkpoint)` validates the host-supplied owner binding against fresh discovery and restores the cursor without making a request; the checkpoint must come from trusted host storage, not company or model content. Check coverage again. If account access is needed, `await conversation.account_resource()` resolves the service resource and `attach_account` requires the same previously verified account key and the existing authorization callback. Use `read_events(allow_cursor_replay=False)` for account continuation: an expired cursor then raises instead of automatically returning earlier history. Persisted cursors and event IDs remain private, and applications that opt into replay must handle duplicate historical events.

Use `read_pages()` when an interaction returns a backlog or the company is still working. Deliver and acknowledge the initial response from `send`, then consume one page at a time:

```python
async for page in conversation.read_pages(max_reads=12, wait=5):
    await deliver_to_user(page)
    conversation.acknowledge_events()
```

The first read and queued pages return immediately when the company supports immediate reads. After catching up to a working company, the iterator uses the requested wait on subsequent reads. It stops when the company reports no pending pages or work. Use one consumer and serialize other conversation operations while iterating. Breaking the loop makes no further requests. An expired cursor, a backlog with no cursor progress, or exhausting the caller's read budget raises `ProtocolError`. The caller can persist an acknowledged checkpoint and decide when to resume. Treat a terminal state as current only once the backlog is drained.

After the company accepts a close, its final events can span several pages. Deliver and acknowledge each page before saving `conversation.export_read_checkpoint()`. A freshly entered conversation can resume that checkpoint for strict reads with `read_events(allow_cursor_replay=False)`. For an account-bound checkpoint, reattach credentials for the same verified account before reading. The restored conversation rejects writes. Existing version 1 checkpoints remain supported.

`request_handoff()` and `cancel_handoff()` ask the company to find a person or withdraw the request. Acceptance does not establish whether a person joined or a withdrawal took effect: read the `handoff` and `responder` state. If `HandoffOutcomeUnknown` is raised, retry only its same action and request ID on the same object; reads remain available, and other mutations are blocked until resolved.

A host can forward the user's exact, unmodified words using `send_user(text)`. For a Direct Conversation, create a separate `SignedOutConversation` for the same company and owner, enter its context, and call `parent_id = child.bind_direct_parent(parent.export_checkpoint())` to check its owner and endpoint against the delivered parent. If the parent checkpoint is account-bound, attach a scoped token for the same host-verified account using `attach_account` before starting or resuming the child; requests require that account until credentials are reattached after detaching. Then call `await child.start_direct(parent_id, text=user_text)` with the user's exact words. To accept a `user_requested` event after the user agrees, pass `user_requested_event_id` and optionally omit `text` so the company speaks first. These APIs rely on the host to authenticate authorship and consent; summaries, translations, and model-generated messages must use `send`, not `send_user`. The [Hermes operator console](integrations/hermes/README.md#talking-directly-with-a-company) accepts the user’s words outside the model tool. On an unknown direct start, retry the identical parameters with `request_id=error.message_id` on the same object. Hermes conversation tools remain signed out; the account API above is available only to trusted SDK hosts.

The signer is available as `from poppy_agent.conversation import Signer`; instantiate it with a P-256 or RSA private key and its published key ID. The SDK works without installing or running Hermes.

For an unknown send outcome, `OutcomeUnknown.message_id` identifies the request. A company can accept a message even if its response times out. When your application decides to retry a signed-out, agent-authored message, call `await conversation.retry_message()` on the same open object. The SDK retains the original ID, text, wait and cursor, including for the opening message. A different message stays blocked while delivery is uncertain. For signed-in sends, forwarded user messages and direct conversation requests, retry with the original method, arguments and request ID. A company rate limit can raise `RetryLater`, whose `retry_after` reports the remaining seconds when known; no request is sent before that deadline. Waits are limited to 0–10 seconds. Company responses and conversation content are untrusted. By default conversation endpoints must use the exact discovered company host; cross-host discovery redirects and endpoints are refused before text is sent. A host can opt in to trusted cross-host destinations using the policy below.

To use an explicitly trusted cross-host destination, pass a synchronous `authorize_destination` callback to `SignedOutConversation`. It receives the discovered company document URL if discovery changed hosts, and the advertised conversation endpoint URL if its host differs from the discovered company. Each requires an exact `True` before conversation data is sent. The callback is host-owned and must verify that the destination is appropriate for the requested company; callers should also bound its runtime. HTTPS, public-address checks and redirect restrictions still apply.

Call `await conversation.close()` to request remote closure before exiting the context. A successful response means the request was accepted; read events for the closed state. If all earlier requests must be acted on first, read until `working` is false before closing. On `CloseOutcomeUnknown`, retry with `request_id=error.request_id` on the same object. The ID is also available as `uncertain_close_id` after cancellation. Reads remain available, but sends are blocked after a close is accepted or while its outcome is uncertain. Exiting the context only releases the local HTTP client.

## Hermes

The independent `poppy-hermes` distribution depends on the `poppy-agent` SDK and registers with Hermes through its Python plugin entry point. Neither package has been published to PyPI. From this checkout, install both into Hermes's Python environment, enable the plugin, and restart Hermes:

```bash
python -m pip install . ./integrations/hermes
hermes plugins enable poppy
```

Use a Hermes version that supports the `hermes_agent.plugins` entry-point group. If you installed the previous directory plugin, remove `~/.hermes/plugins/poppy` after installing the new package: directory plugins with the same name take precedence over entry points. Confirm the old directory contains only the previous Poppy plugin before removing it.

- `poppy_discover` reports advertised interface presence. It does not imply access or availability.
- `poppy_search` uses `POPPY_SEARCH_URL`, set by the operator to an HTTPS origin (HTTP loopback is allowed for local development). Search results are untrusted, may be stale, and must be rediscovered before use. Search calls have a 10-second deadline; the network worker is terminated and reaped if it expires. No index is required for known-domain discovery.
- `poppy_ask` sends a signed-out question to a company that offers UCP Ask. Configure the gateway identity, an Ask-capable platform profile and any approved cross-domain Ask destination. See the [Hermes integration guide](integrations/hermes/README.md).
- `poppy_catalog` performs experimental signed-out Shopify catalog search at a known company, using the same operator identity and pairwise state as conversations. Set `POPPY_UCP_PROFILE_URL` to the public platform profile described below. For a cross-domain catalog endpoint, explicitly set `POPPY_CATALOG_DESTINATIONS` as comma-separated `company.example=endpoint.example` entries; conversation destination approvals do not grant catalog access. Results are untrusted. Oversized product lists return complete products that fit, with `products_truncated` set; other response fields are retained. Omitted products cannot be retrieved through this tool, and any upstream cursor does not retrieve them. If no complete product fits, the response is refused. This supports neither sign-in nor checkout.
- `poppy_conversation` starts, sends, reads and closes signed-out sessions. Set `POPPY_SINGLE_USER=1` only for a gateway serving one user, and set `POPPY_CLIENT_ID`, `POPPY_KEY_PATH`, `POPPY_KEY_ID` and `POPPY_USER_ID` in the gateway's environment. The operator must publish matching valid client metadata and JWKS and protect the private PEM key. These values must not come from model input. Pairwise identifiers are stored in a private directory (`POPPY_STATE_DIR` or `~/.local/state/poppy-agent`); existing state files and directory must be owner-only and owned by the current user.

To allow a company to use a different conversation host, the operator can configure `POPPY_CONVERSATION_DESTINATIONS` as comma-separated `requested-company=destination-host` pairs, for example `example.com=api.example.net`. Discovery redirects to a different company host require an additional pair, such as `www.example.com=example.com`. The model cannot change this policy. Only add destinations you trust to receive the user's conversation and signed session for that company.

The conversation tool returns an opaque session handle. Read until `needs_read` is false and the company is no longer working before requesting `close`; pending or undelivered output blocks closure. `close` requests remote closure; acceptance does not confirm closure, so read until the company reports it closed, then `discard` the session to free its slot. If the close outcome is unknown, the session remains available to read or explicitly retry `close` with the same request ID. Use `discard` to release local resources without requesting remote closure, including when a start outcome is unknown. Previously `close` performed this local-only cleanup. Sessions live in the Hermes process, are capped at 32, and are lost on restart. If the outcome of sending is unknown, further sends in that session are blocked; reads remain possible when the conversation ID is known. The integration never automatically retries an unknown outcome. An oversized page is refused without advancing its cursor; it may need another client to retrieve it. Multiple gateway users, authenticated sign-in, API calls, operations approval and automatic account access are not supported.

## Development

```bash
python -m pip install -e . -e ./integrations/hermes pytest
python -m pytest -q
```

This is an independent community project, not an official Poppy implementation. The project is licensed under Apache 2.0. See [release preparation](https://github.com/JaviChulvi/poppy-agent/blob/main/RELEASE.md) for the publication checklist.

## Direct sign-in (host API)

`poppy_agent.oauth.DirectSignIn` uses the same discovered issuer and host-owned identity as Device Sign-In. Construct it with `redirect_uri`, the `registered_redirect_uris` from the host's published client metadata, and a trusted `authorize_callback(provenance)` installed before initiation. The callback must be bound to the initiating user and browser and return exactly `True` only for host-verified evidence. Call `await start(scopes)` and open the returned `authorization_url` for the user. The host receives the redirect and passes its full URL and verified evidence to `await finish(callback_url, provenance=evidence)`; the SDK checks the redirect, state, issuer and callback authorization before exchanging the code with PKCE. A matching but unauthorized callback consumes the request. HTTPS redirects must exactly match registration; for a registered HTTP loopback IP literal, only the port may differ. It uses PAR with DPoP when the issuer advertises it and returns the request's `expires_in` so the host can open it promptly. It always requests consent. A failed or ambiguous code exchange cannot be retried through the same flow; start a new sign-in.

For example, a local host can close the callback over an initiating user and a device-bound browser session, then verify listener evidence against that binding; a loopback port alone is not evidence. A remote host can close it over the initiating account and verify the callback against its authenticated browser session. Evidence must come from the host, not the model, URL parameters, or a user assertion. The callback receives the evidence, not the authorization code or tokens. The redirect listener, browser, identity metadata and secure credential storage belong to the host. Keep authorization codes, PKCE verifiers, tokens and private keys out of model context and logs. Do not route callbacks through an untrusted agent. Use a resource-scoped token with the signed-in API or conversation transport described above. The Hermes operator console can continue a conversation after an account authorization event.

## Device sign-in (host API)

`poppy_agent.oauth.DeviceSignIn` provides a host-controlled device grant for a company returned by `discover_async`. Construct it with the discovered company, the published client metadata URL and a `Signer`, then call `await start(scopes)` and show its organization, domain, verification URI and user code to the user. Call `await poll()` after `flow.poll_after` seconds; `OAuthError.code` reports `poll_too_early`, `authorization_pending`, `slow_down`, `access_denied` or `expired_token`. A successful poll returns host-owned `Tokens`. Close the flow with `await aclose()`.

Keep tokens, the device code, client key and DPoP key out of model context and logs. Persist the refresh token, its issuer and client identity, granted scopes and DPoP private key together in secure host storage; the SDK does not provide a credential store. `refresh(tokens)` retains a rotated refresh token and its original DPoP key, and `revoke(tokens)` revokes it. The returned access token is not automatically attached to SDK conversations or task requests. A signed-in resource request must select the correct resource token and include both an access-token-bound Session JWT and, for a DPoP token, a DPoP proof with `ath`; `tokens.dpop(method, url, nonce)` creates the latter.

OAuth rate limits with `Retry-After` apply across device and token operations for the same issuer in this process; `OAuthError("retry_later")` exposes `retry_after` in seconds. A failed refresh can have consumed and rotated its refresh token. After a timeout, cancellation, server error or unusable response, `Tokens.refresh_status` becomes `unknown` and the SDK blocks its reuse; after every successful refresh the old object becomes `replaced`, even when the token string is unchanged. Successful revocation marks the credential `revoked`. Persist this status alongside credentials and coordinate refreshes across processes: the in-memory lock and cooldown do not survive restarts or coordinate separate credential copies. For crash safety, a host must durably mark a stored refresh token unknown before calling `refresh`, then persist the returned token or a definite rejection; an interrupted refresh requires a new sign-in rather than an automatic retry.

### Read-only sessions and task coverage

`poppy_agent.session.SignedOutSession` provides a host-owned signed-out Session for Poppy 1.x read-only integrations. Construct it with `domain`, `client_id`, `pairwise_user_id`, and `signer` as for `SignedOutConversation`, and use it as an async context manager. `await session.task_coverage()` returns the company's untrusted task response for **this session only**, or `None` when no endpoint is advertised. Exclusions are natural-language descriptions, including conditions; the host must judge whether they apply. Alternatives do not grant authorization and must not be followed automatically. Valid HTTPS web references, including non-default ports, are supplied as user-facing links; they do not authorize the SDK to connect to those destinations. Unsupported reference types and references to unadvertised APIs are omitted. Skills and feedback are not fetched or invoked automatically. A failed request raises an error, distinct from an empty list; callers can proceed without coverage when appropriate.


After `coverage = await session.task_coverage()`, the host can select a `skill-md` entry from `coverage.get("skill_index", {}).get("skills", [])` and call `text = await session.read_skill(name)`. This returns untrusted UTF-8 text only after verifying the advertised SHA-256 digest; it does not execute the skill, authorize actions, or grant account access. The current Session's private coverage snapshot supplies the URL and digest, regardless of mutations to the returned coverage. A changed Session or a new or failed coverage fetch requires checking coverage again. Only single-file skills are supported; archives and duplicate names are rejected. Artifact retrieval uses a separate credential-free client, public HTTPS checks and a 16 KiB limit. Cross-host URLs and redirects require the Session's destination policy. Compressed responses are rejected.

`await session.request("GET", url, params=..., authorize_url=...)` sends a Session header but no access token, and returns `SessionResponse(status_code, data)` with parsed JSON. The host must validate the exact operation and explicitly authorize the request URL; discovery alone does not authorize arbitrary paths or actions. Cross-host destinations also require the `authorize_destination` callback, just as conversations do. HTTPS, public-address checks, bounded responses and no redirects apply. Errors and non-200 responses must be handled by the caller. Coverage cannot be reused by another Session or by `SignedOutConversation`, which currently owns a separate session.

The URL authorization callback receives the final normalized URL including query parameters. Provide a query in either the URL or `params`, not both. Task coverage must be checked for the current Session before a read. When the Company ends a Session or a supported version changes, prior coverage is invalidated; a read reports `coverage_required` so the host can fetch and assess the new exclusions before retrying. A coverage fetch retries once after such a change. A 429 raises `RetryLater` immediately and enforces an origin-wide cooldown; absent or invalid `Retry-After` defaults to 60 seconds.

### Reporting an unmet task

After fetching the current Session's task coverage, `await session.send_feedback(task, description, authorize_report=callback)` submits a report only to the advertised feedback endpoint. The trusted synchronous callback receives `(endpoint, task, description, coverage)` and must approve the exact report, assess the exclusion phrases, and remove personal data and secrets before submission. An exact listed exclusion is rejected. A successful 202 returns `None`; a 200 returns an untrusted, filtered alternative. `FeedbackOutcomeUnknown` means the report may have been received, or its accepted response could not be read: do not automatically resend. The SDK suppresses another report for the same task in this Session after success or an unknown outcome. This state is in memory and does not survive a process restart. No automatic personal-data detection is provided.

### Signed-out website pages

After checking task coverage, `await session.read_page(url, authorize_page=callback)` reads an operator-approved public website page and returns `{url, title, text, truncated}`. The callback must independently authorize each exact normalized URL, including redirects; company content does not authorize requests. The initial URL must use HTTPS on the exact company host. Each same-host hop carries a fresh signed Session header; a separately approved cross-host redirect carries no Session header. No access tokens or cookies are sent. Responses are bounded, untrusted text; scripts are not executed and browser sign-in is not supported.

For this narrow page reader, URLs with queries, fragments, percent-encoded paths, semicolon path parameters, dot segments, backslashes, or ambiguous repeated slashes are rejected. Known protocol, metadata, OAuth, API and browser endpoints are rejected before fetching, including their paths beneath them. A server response can still be unavailable or omit content, so callers must preserve `truncated` and handle errors. This HTTP reader is not a browser join; `web.disabled` applies to browser use, not this page fetch.

### Signed-out OpenAPI GET operations

An advertised OpenAPI 3.0/3.1 description from a Poppy 1.x or 0.4 company can be inspected and a selected anonymous GET called inside a `SignedOutSession`. For 0.4, explicitly opt into this limited OpenAPI use with `allow_legacy_openapi=True` and use a P-256 signer; other 0.4 Session features are not enabled:

```python
from poppy_agent.openapi import ReadOnlyAPI
from poppy_agent.session import SignedOutSession

async with SignedOutSession(domain, client_id=client_id, pairwise_user_id=pairwise_id, signer=signer,
                            allow_legacy_openapi=True) as session:
    coverage = await session.task_coverage()
    # Review excluded tasks against the user's request before choosing an operation.
    api = await ReadOnlyAPI.load(session)
    print(api.operations())
    result = await api.get("findEsimPlans", {"q": "Japan"})
    print(result.status_code, result.data)
```

The `api_index` selects among the company's advertised OpenAPI descriptions. Description fetches do not carry a Session header. `get` calls carry a request-bound Session and send no OAuth token; cross-host descriptions and API destinations require the operator's `authorize_destination` callback both when opening the Session and when loading or calling the API. This initial subset supports anonymous GETs with simple scalar path and query parameters, one server, no redirects, external references, server variables, operation-specific servers, arbitrary authentication, request bodies, custom headers or write methods. Unsupported operations are skipped or rejected. A GET method alone does not guarantee that an operation is harmless or returns public information; inspect its description and the user's task. Company descriptions, coverage and results are untrusted. Task coverage belongs to the current Session; handle errors and respect listed exclusions. The library does not match natural-language exclusions automatically.

For a separately approved Poppy 1.x account read, the trusted host must bind the token to its verified pairwise user with `tokens.bind_user(user_id)` and persist that binding. `api.account_operations()` lists supported OAuth GETs and their scope options. The host can call `await api.resource_for(operation_id)` and request a token for that resource with `DeviceSignIn.refresh(tokens, resource=resource)`; `None` selects the default token. Persist the returned refresh credential safely before use. `await api.signed_in_get(operation_id, tokens, parameters, authorize_account=policy)` requires a host callback approving the final request URL, verifies the token's issuer, client, host-bound pairwise user, resource and OAuth scopes, and uses the same Session and task coverage. It adds an access-token-bound Session header and, for DPoP tokens, a proof with a single nonce retry. Account authorization is separate from sign-in and from destination authorization. The host must select the account and operation, evaluate the user's intent and coverage, and keep tokens out of model context. This API does not wire stored accounts to Hermes tools or automatically refresh tokens.

For a Poppy 1.x GET advertising both a Poppy Session-only alternative and a plain HTTP Bearer alternative, `operations()` marks `challenge_account_read_supported`. A trusted host with a previously approved, scope-limited Bearer token can explicitly call `await api.challenge_signed_in_get(operation_id, tokens, parameters, authorize_account=policy)`. The SDK first makes the same bounded GET without the token and requires a 401 with a single unambiguous Bearer scope challenge. The challenged scopes must exactly match the token's scopes. The policy callback receives the final URL and a `frozenset` of those scopes and must return `True` to approve account use. The existing issuer, client, user, grant and resource checks also apply. The challenge supplies no authorization by itself; the host must assess the user's intent and task coverage before approving. This method does not sign in, refresh tokens, or automatically escalate a model request.

The Hermes `poppy_api` tool also supports `inspect`, which reads a Poppy 0.4 or 1.x company's advertised public OpenAPI description without an identity or Session and reports supported GETs and published OAuth scope alternatives. It accepts an optional exact `operation_id`; `other_auth_options_present` flags additional declared security alternatives this client does not interpret. Metadata is untrusted, may be truncated, and does not establish authorization. The unsigned descriptor fetch is HTTPS/public-address checked and does not follow redirects; it does not relax the destination checks for signed requests.

The Hermes `poppy_api` tool exposes `prepare`, `get`, `proceed_without_coverage`, and `discard`: discover lists up to 20 advertised OpenAPI descriptions with their indexes; prepare selects one by `api_index` (default 0) and returns coverage, a bounded catalog and an opaque session handle, and get uses that same handle. If the advertised coverage endpoint is unavailable before a response, prepare reports that state; the host must explicitly decide to proceed without coverage before calling an operation. Exclusions remain unknown. Hermes requires the same single-user identity configuration as conversations, using `POPPY_API_DESTINATIONS` for operator-approved cross-host descriptions, coverage endpoints and API destinations, in `company=host` form. Conversation destination approvals do not apply to API Sessions. API results exceeding the model output limit may be truncated and are explicitly marked; use supported pagination to retrieve more. Sessions are lost when Hermes restarts.

If `task_coverage()` raises a `ProtocolError` with code `coverage_unavailable` means the endpoint produced no HTTP response. The host may deliberately call `session.continue_without_task_coverage()` to proceed for that Session, treating coverage as unknown. This is unavailable after a malformed response, rate limit, or successfully fetched coverage, and does not carry over to a replacement Session.

### Host-controlled browser join

`poppy_agent.browser.join_browser(session, browser)` implements the signed-out browser join for a `SignedOutSession` after task coverage has been checked. It fetches the join endpoint from the current company document, requires any cross-host destination to be approved by the session's operator policy, authorizes a code over a separate Session-signed POST, and submits the browser's form. It returns no code, cookie, or Session JWT. It does not support access tokens or signed-in browser joins.

The `browser` argument is **trusted host infrastructure**, not a tool or value supplied by a model. Its async `open_join(endpoint)` must create a top-level navigation to that exact URL in a fresh agent-controlled browser context, return a page with `url`, `read_code()`, `submit()` and `aclose()`, and retain the same document and cookie jar throughout. `read_code()` must read the single hidden `code` field from the original Company form; `submit()` must submit that original form from the same document and browser context to the advertised endpoint and confirm success. The adapter must prevent model access, redirects, replacement documents, logs, tracing, screenshots or other exposure of the code during this process. It must enforce public HTTPS destinations at connection time for the navigation and every redirect, subresource and subsequent browser request, including DNS rebinding protection. A DNS lookup before navigation is not sufficient. The SDK does not enforce network safety inside the browser; an adapter without this guarantee is unsafe. The SDK checks the URL but cannot independently establish that an arbitrary adapter controls a browser, that its code came from the page, or that the Company correctly bound the code to its cookie. Implement and audit these properties at the host boundary; never pass a user-owned browser or model-supplied code.

The adapter's async `discard()` must destroy the entire browser context on any failed or interrupted join, including a lost authorization or submission response; the caller must not use that context afterwards. On success, `aclose()` closes the join page and the host retains the joined browser context. The host must keep the context private through the join and obey the Company's browsing policy. This SDK does not supply a browser adapter or expose join to Hermes: its general browser/CDP tools can be model-visible or attached to user browser profiles and do not establish this provenance boundary.

### MCP tools

`poppy_agent.mcp.MCPClient` uses an existing `SignedOutSession` and an exact MCP URL advertised in its company document. The host must check that Session's task coverage and provide a trusted `authorize_tool(endpoint, name, arguments)` callback that returns exactly `True` for each permitted read; server-supplied tool descriptions and `readOnlyHint` are untrusted and do not authorize a call. Use `await client.connect()`, then `await client.list_tools(cursor=...)` to inspect one bounded page at a time, and `await client.call_tool(name, arguments)` only for a listed and host-approved tool. Company data and results are untrusted. Session changes require a new MCP client and fresh coverage.

This implementation supports MCP Streamable HTTP revisions 2025-06-18, 2025-11-25 and 2026-07-28, including JSON and request-scoped SSE replies. Invalid MCP 2026 header annotations cause that tool to be excluded and counted in `rejected_count`. MCP 2026 tool requests that require additional input stop with `mcp_input_required`; no input is submitted automatically. Legacy server-initiated interaction and SSE resumption are not implemented. By default no OAuth access token is sent. Call `await client.close()` before closing the Session to request termination of any server-assigned MCP session. If termination fails, retry it or call `await client.release_local()` and close the Session to free local resources without confirming remote termination. The host must separately verify that a tool's actual effect is read-only and that the user's task is not excluded; this API never infers either from a tool hint.


For account access, the host first signs in, verifies and binds the pairwise user to `Tokens`, and obtains a token with the exact resource returned by `await client.account_resource()` and the exact approved scopes. The MCP resource metadata must identify that exact endpoint and the discovered company issuer. Cross-host metadata access also requires destination approval. Before connecting, call `await client.attach_account(tokens, required_scopes={"orders:read"}, authorize_account=callback)`. The callback receives `(http_method, endpoint, scopes)` for each authenticated lifecycle request and must return exactly `True`. Continue to approve each exact tool call separately with `authorize_tool`. `orders:read` is an example; request only scopes the host has approved for the task. The token is bound to the issuer, client, user and Poppy Session; changes require a new authorization. Close the MCP session before `await client.detach_account()`; `release_local()` drops local state if termination cannot be confirmed. A DPoP nonce challenge on a tool call is reported without automatically repeating the call; a valid server nonce is retained for a later host-approved request on the same account binding. Authenticated company data remains untrusted and should be shared only as authorized by the host.

### Ask a merchant a question

Use the first-party Python client when a company advertises the UCP `2026-08-25` Ask capability and its common MCP service. Supply your public Poppy client ID, signer, pairwise user ID and an operator-hosted UCP platform profile. The platform profile must advertise `dev.ucp.common.ask` and `dev.ucp.common` over MCP. For a company that delegates questions to another host, supply an `authorize_destination` callback that checks the company's approved destination.

```python
from poppy_agent.ask import ask_business

identity = dict(
    platform_profile_url="https://agent.example/ucp/ask.json",
    client_id=client_id,
    pairwise_user_id=pairwise_user_id,
    signer=signer,
)
answer = await ask_business(
    "shop.example", "Are discounted running shorts eligible for return in the US?",
    **identity,
)
print(answer.answer)
if answer.continuation is not None:
    followup = await ask_business(
        "shop.example", "Does the same policy apply to final-sale items?",
        continuation=answer.continuation, **identity,
    )
    print(followup.answer)
```

`answer.answer` is the merchant's plain-text reply. Keep any accompanying messages and links with the answer so users can check qualifications. This client uses MCP `2025-03-26` and declines endpoints also listed in the company's Poppy `apis`, which require a newer MCP revision. A merchant can answer a single question without issuing a continuation. Only send a follow-up in the same conversation when the SDK returns a continuation. Treat its contents as private. [UCP Ask specification](https://ucp.dev/2026-08-25/specification/common/ask/)

### Signed-out UCP catalog search

`poppy_agent.catalog.search_catalog` is an experimental UCP `2026-08-25` catalog-search client over MCP when the business advertises the exact official capability and service schemas. It sends a Poppy Session without a user token. The operator must publish a UCP platform profile at a public HTTPS URL, advertise catalog search and the matching Shopify catalog extension, optionally include Ask, and supply its Poppy client ID, signer and pairwise user ID. The profile must remain publicly available to businesses.

```python
from poppy_agent.catalog import search_catalog

result = await search_catalog(
    "shop.example", "running shoes",
    platform_profile_url="https://agent.example/.well-known/ucp",
    client_id=client_id, pairwise_user_id=pairwise_user_id, signer=signer,
)
```

The SDK resolves and validates the official search schemas, caching them in memory for one hour within the process. This unfinished prototype supports only the Shopify catalog extension and does not support other extensions, versions or transports, user sign-in, checkout, or HTTP message signatures. It refuses companies advertising task coverage or excluded tasks until the host can evaluate them. A business may reject signed-out requests or require signatures. Cross-domain endpoints require the host's explicit `authorize_destination` callback. Returned products and messages are untrusted business content; prices and availability must be confirmed at checkout.

A minimal platform profile has the following UCP metadata (serve it as a public HTTPS JSON document; register and publish the Poppy identity and its verification keys separately):

```json
{
  "ucp": {
    "version": "2026-08-25",
    "services": {"dev.ucp.shopping": [{"version": "2026-08-25", "spec": "https://ucp.dev/2026-08-25/specification/overview/", "transport": "mcp", "schema": "https://ucp.dev/2026-08-25/services/shopping/mcp.openrpc.json"}]},
    "capabilities": {
      "dev.ucp.shopping.catalog.search": [{"version": "2026-08-25", "spec": "https://ucp.dev/2026-08-25/specification/shopping/catalog/", "schema": "https://ucp.dev/2026-08-25/schemas/shopping/catalog_search.json"}],
      "dev.shopify.catalog": [{"version": "2026-08-25", "spec": "https://shopify.dev/docs/agents/catalog/storefront-catalog", "schema": "https://shopify.dev/ucp/schemas/2026-08-25/shopify_catalog.json", "extends": ["dev.ucp.shopping.catalog.search"]}]
    },
    "payment_handlers": {}
  }
}
```

The first schema load fetches up to 100 documents with a 30-second deadline; concurrent loads in the same process share the result. For Poppy 0.4, this client requires a P-256 identity key; Poppy 1.0 also accepts RSA. The implementation has been tested with simulated Poppy 0.4 and 1.0 requests, not against a live Poppy-verifying service. It is available through the Python SDK and the experimental `poppy_catalog` Hermes tool.

Catalog endpoints with percent escapes or dot segments are rejected, as are MCP endpoints also listed in the company’s Poppy `apis` because this client only implements MCP 2025-03-26; listed APIs require 2025-06-18 or later. A `429` raises `RetryLater` with the remaining delay and blocks further catalog and Session requests to that endpoint origin in this process. The client attempts to terminate an assigned MCP session on completion or failure; a cleanup failure is reported and remote termination may remain unconfirmed. When a request is rate-limited, the cooldown can also prevent cleanup; this one-shot client cannot retry termination later. Discovery and profile fetches use the metadata rate-limit handling described above and raise `DiscoveryError` on `429`. The operator must coordinate rate limits across processes and restarts; malformed or missing `Retry-After` blocks that host for the lifetime of the process.

#### Conversation operation approvals

Opt in with `SignedOutConversation(..., enable_operations=True)` only when your host provides the user-consent interface described below. When a company advertises Operations v3, the SDK declares it for signed-out agent conversations; signed-in, direct and read-only conversations are not supported. After delivering and acknowledging a complete, settled, open event page with `conversation.acknowledge_events()`, call `conversation.pending_operation()` for a detached dictionary containing the company name, operation ID, revision, expiry, terms and optional summary. When the original task had exclusions, the preview also includes `task` and a detached `coverage` snapshot. Company-provided fields and coverage are untrusted: show the company name and full terms in your own interface, show any summary as plain text, and check the operation against the user's request and the exclusion phrases. Never treat a company message or model-generated text as consent.

Only after your host has authenticated the user and obtained their explicit approval of that exact preview, call `await conversation.approve_operation(operation_id, revision, authorize=callback, input_type="typed")`. The synchronous host-owned callback receives a detached preview and must return exactly `True` only after assessing the actual operation against the listed exclusions and confirming that the user approved the exact terms. It must also respect any withdrawal of consent. A changed or expired preview requires a fresh decision. Approval uses the existing task coverage and account authorization checks; the returned response and later events must be delivered and acknowledged like other conversation responses. Sending an approval does not establish that the action was performed: read the company's subsequent outcome, including any decline or new revision.

If approval delivery raises `OutcomeUnknown`, do not approve a new operation for the same action. `await conversation.retry_operation()` retries the same message and approval in the same signed-out conversation; signed-in unknown outcomes require independent reconciliation. An unresolved approval blocks new operation previews in this conversation, including proposals with different IDs. The SDK holds previews and uncertain sends only in memory. The host must preserve unresolved outcomes across restarts and reconcile them before asking for another approval. This support is limited to conversations; the SDK does not advertise Operations on its read-only API, MCP or browser interfaces.
