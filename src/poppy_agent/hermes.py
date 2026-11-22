"""Single-user Hermes host for signed-out Poppy conversations."""
import asyncio
import json
import os
import secrets
import stat
import threading
from pathlib import Path

from cryptography.hazmat.primitives.serialization import load_pem_private_key
from personal_agent_protocol import JoseSigner
from personal_agent_protocol.pairwise import SqlitePairwiseUserIdStore
from personal_agent_protocol.errors import PersonalAgentProtocolError

from .conversation import OutcomeUnknown, SignedOutConversation


class Host:
    """Own live sessions on one loop; opaque handles expire when Hermes restarts."""
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.sessions = {}
        self.session_lock = asyncio.Lock()

    def call(self, action, **params):
        return asyncio.run_coroutine_threadsafe(self._call(action, **params), self.loop).result()

    async def _call(self, action, *, domain=None, text=None, session=None):
        async with self.session_lock:
            return await self._call_locked(action, domain=domain, text=text, session=session)

    async def _call_locked(self, action, *, domain=None, text=None, session=None):
        client_id = os.environ.get("POPPY_CLIENT_ID")
        key_path = os.environ.get("POPPY_KEY_PATH")
        key_id = os.environ.get("POPPY_KEY_ID")
        user_id = os.environ.get("POPPY_USER_ID")
        if os.environ.get("POPPY_SINGLE_USER") != "1" or not all((client_id, key_path, key_id, user_id)):
            return {"success": False, "error": "identity_not_configured"}
        conversation = None
        handle = session
        try:
            if action == "start":
                if len(self.sessions) >= 32:
                    return {"success": False, "error": "session_limit"}
                signer = JoseSigner(load_pem_private_key(Path(key_path).read_bytes(), password=None), key_id=key_id)
                root = Path(os.environ.get("POPPY_STATE_DIR", str(Path.home() / ".local/state/poppy-agent")))
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                root_stat = root.lstat()
                if not stat.S_ISDIR(root_stat.st_mode) or root_stat.st_uid != os.getuid() or root_stat.st_mode & 0o077:
                    raise ValueError("State directory is not private")
                db = root / "pairwise.sqlite3"
                descriptor = os.open(db, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                try:
                    info = os.fstat(descriptor)
                    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                        raise ValueError("State database is not private")
                finally:
                    os.close(descriptor)
                store = SqlitePairwiseUserIdStore(db)
                async def pairwise(issuer):
                    return await store.get_or_create(tenant_id="hermes", local_user_id=user_id, company_issuer=issuer)
                conversation = SignedOutConversation(domain, client_id=client_id, pairwise_user_id=pairwise,
                                                     signer=signer, tenant_id="hermes")
                await conversation.__aenter__()
                handle = secrets.token_urlsafe(24)
                self.sessions[handle] = conversation
                previous_cursor = None
                reply = await conversation.send(text, wait=10)
            else:
                conversation = self.sessions.get(session)
                if conversation is None:
                    return {"success": False, "error": "unknown_session"}
                if action == "close":
                    del self.sessions[session]
                    await conversation.__aexit__(None, None, None)
                    return {"success": True}
                previous_cursor = conversation.cursor
                if action == "send":
                    if conversation.uncertain_message_id:
                        return {"success": False, "error": "outcome_unknown", "session": handle,
                                "message": "A previous message has an unknown outcome; further sends are disabled."}
                    reply = await conversation.send(text, wait=10)
                elif action == "read":
                    if conversation.conversation_id is None:
                        return {"success": False, "error": "outcome_unknown", "session": handle}
                    reply = await conversation.read_events(wait=10)
                else:
                    return {"success": False, "error": "invalid_input"}
            payload = {"success": True, "session": handle,
                       "needs_read": not hasattr(reply, "events") or bool(getattr(reply, "working", False)) or bool(getattr(reply, "has_more", False)),
                       "reply": reply.model_dump(mode="json", exclude_none=True)}
            if len(json.dumps(payload, ensure_ascii=True)) > 16000:
                conversation.cursor = previous_cursor
                return {"success": False, "error": "response_too_large", "session": handle}
            return payload
        except OutcomeUnknown:
            return {"success": False, "error": "outcome_unknown", "session": handle,
                    "message": "The message may have reached the company. Do not automatically retry."}
        except PersonalAgentProtocolError as exc:
            return {"success": False, "error": exc.code, "message": exc.message, "session": handle}
        except Exception:
            return {"success": False, "error": "conversation_failed", "session": handle,
                    "message": "Could not complete the signed-out conversation."}


_host = None
_lock = threading.Lock()


def converse(action, **params):
    global _host
    with _lock:
        if _host is None:
            _host = Host()
    return _host.call(action, **params)
