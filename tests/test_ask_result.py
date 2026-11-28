from dataclasses import FrozenInstanceError

import pytest

from poppy_agent._ask_result import parse_ask_response


BINDING = ("company", "endpoint", "platform", "client", "user")


def test_plain_only_answer_and_untrusted_content():
    data = {"answer": {"plain": "Hello"}, "messages": [{"type": "warning", "code": "x", "content": "Caution"}],
            "links": [{"type": "faq", "url": "https://example.com"}]}
    result = parse_ask_response(data, binding=BINDING)
    data["messages"][0]["content"] = "changed"
    assert result.answer == "Hello"
    assert result.messages[0]["content"] == "Caution"
    assert result.links == [{"type": "faq", "url": "https://example.com"}]
    assert result.continuation is None
    assert parse_ask_response({"answer": {"plain": "yes"}}, binding=BINDING).messages == []


def test_continuation_is_bound_immutable_and_opaque():
    result = parse_ask_response({"answer": {"plain": "yes"}, "conversation": {"id": "merchant-secret"}}, binding=BINDING)
    continuation = result.continuation
    assert continuation._conversation(BINDING) == {"id": "merchant-secret"}
    assert "merchant-secret" not in repr(continuation)
    assert "merchant-secret" not in repr(result)
    with pytest.raises(ValueError):
        continuation._conversation(BINDING[:-1] + ("another",))
    assert continuation._claim(BINDING, "follow up")[0] == {"id": "merchant-secret"}
    with pytest.raises(ValueError, match="already used"):
        continuation._claim(BINDING, "follow up")
    with pytest.raises(FrozenInstanceError):
        continuation._id = "other"
    with pytest.raises(TypeError):
        type(continuation)(None, "other", None, BINDING)


def test_expiry_and_invalid_response():
    expired = parse_ask_response({"answer": {"plain": "yes"}, "conversation": {"id": "a", "expires_at": "2000-01-01T00:00:00Z"}}, binding=BINDING)
    with pytest.raises(ValueError, match="expired"):
        expired.continuation._conversation(BINDING)
    for data in ({"answer": {}}, {"answer": {"plain": "yes"}, "conversation": {"id": "a", "expires_at": "tomorrow"}},
                 {"answer": {"plain": "yes"}, "messages": [{"type": "warning", "content": "x"}]},
                 {"answer": {"plain": "yes"}, "links": [{"url": "https://example.com"}]}):
        with pytest.raises(ValueError):
            parse_ask_response(data, binding=BINDING)
