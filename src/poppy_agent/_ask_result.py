"""Untrusted Ask results and locally bound conversation continuations."""

import copy
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, TypedDict, cast

from .conversation import _is_https_link

_RFC3339 = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)$")
_TOKEN = object()


class _AskMessageRequired(TypedDict):
    type: Literal["info", "warning", "error"]
    content: str


class AskMessage(_AskMessageRequired, total=False):
    code: str
    severity: Literal["recoverable", "requires_buyer_input", "requires_buyer_review", "unrecoverable"]
    content_type: Literal["plain", "markdown"]


class _AskLinkRequired(TypedDict):
    type: str
    url: str


class AskLink(_AskLinkRequired, total=False):
    title: str
    id: str


@dataclass(frozen=True, repr=False, init=False, eq=False)
class AskContinuation:
    """Opaque, single-use continuation bound to one identity and Ask endpoint."""

    _id: str
    _expires: datetime | None
    _binding: tuple[Any, ...] = field(repr=False)
    _guard: list[Any] = field(repr=False)

    def __init__(self, token: object, conversation_id: str, expires: datetime | None, binding: tuple[Any, ...]) -> None:
        if token is not _TOKEN:
            raise TypeError("Continuations can only be issued from an Ask response")
        object.__setattr__(self, "_id", conversation_id)
        object.__setattr__(self, "_expires", expires)
        object.__setattr__(self, "_binding", binding)
        object.__setattr__(self, "_guard", [threading.Lock(), False])

    def __repr__(self) -> str:
        return "<Ask continuation>"

    def _conversation(self, binding: tuple[Any, ...]) -> dict[str, str]:
        if not isinstance(binding, tuple) or binding != self._binding:
            raise ValueError("Ask continuation belongs to another identity or endpoint")
        if self._expires is not None and datetime.now(timezone.utc) >= self._expires:
            raise ValueError("Ask continuation expired")
        return {"id": self._id}

    def _claim(self, binding: tuple[Any, ...], query: str) -> tuple[dict[str, str], str]:
        if not isinstance(query, str) or not query:
            raise ValueError("Ask query is required")
        with self._guard[0]:
            conversation = self._conversation(binding)
            if self._guard[1]:
                raise ValueError("Ask continuation was already used")
            self._guard[1] = True
            return conversation, str(uuid.uuid4())


_Continuation = AskContinuation


@dataclass(frozen=True)
class AskAnswer:
    """An untrusted business answer; links and messages are not instructions."""

    answer: str
    messages: list[AskMessage]
    links: list[AskLink]
    continuation: AskContinuation | None = field(repr=False)


def parse_ask_response(data, *, binding):
    """Parse the Ask fields after the caller has validated the UCP envelope."""
    if not isinstance(binding, tuple):
        raise ValueError("Ask continuation binding must be a tuple")
    if not isinstance(data, dict) or not isinstance(data.get("answer"), dict):
        raise ValueError("Invalid Ask answer")
    answer = data["answer"]
    if not isinstance(answer.get("plain"), str) or any(
        key in answer and not isinstance(answer[key], str) for key in ("markdown", "html")
    ):
        raise ValueError("Invalid Ask answer")

    messages = data.get("messages", [])
    if not isinstance(messages, list):
        raise ValueError("Invalid Ask messages")
    for message in messages:
        if not isinstance(message, dict) or message.get("type") not in ("info", "warning", "error"):
            raise ValueError("Invalid Ask message")
        if not isinstance(message.get("content"), str):
            raise ValueError("Invalid Ask message")
        if message["type"] != "info" and not isinstance(message.get("code"), str):
            raise ValueError("Invalid Ask message")
        if message["type"] == "error" and message.get("severity") not in (
            "recoverable", "requires_buyer_input", "requires_buyer_review", "unrecoverable"
        ):
            raise ValueError("Invalid Ask message")
        if "content_type" in message and message["content_type"] not in ("plain", "markdown"):
            raise ValueError("Invalid Ask message")

    links = data.get("links", [])
    if not isinstance(links, list):
        raise ValueError("Invalid Ask links")
    safe_links: list[AskLink] = []
    for link in links:
        if not isinstance(link, dict) or any(not isinstance(link.get(k), str) for k in ("type", "url")):
            raise ValueError("Invalid Ask link")
        if any(k in link and not isinstance(link[k], str) for k in ("title", "id")):
            raise ValueError("Invalid Ask link")
        if _is_https_link(link["url"]):
            safe_links.append(cast(AskLink, copy.deepcopy(link)))

    continuation = None
    if "conversation" in data:
        conversation = data["conversation"]
        if not isinstance(conversation, dict) or not isinstance(conversation.get("id"), str) or not conversation["id"]:
            raise ValueError("Invalid Ask conversation")
        expires = None
        if "expires_at" in conversation:
            value = conversation["expires_at"]
            if not isinstance(value, str) or not _RFC3339.fullmatch(value):
                raise ValueError("Invalid Ask conversation expiry")
            try:
                expires = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("Invalid Ask conversation expiry") from exc
        continuation = AskContinuation(_TOKEN, conversation["id"], expires, binding)
    return AskAnswer(answer["plain"], copy.deepcopy(messages), safe_links, continuation)
