"""Telegram command-only inbound policy tests."""

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_inbound import _telegram_command_only_allowed
from gateway.session import SessionSource


def _source(chat_type="dm", platform=Platform.TELEGRAM):
    return SessionSource(platform=platform, chat_id="12345", chat_type=chat_type)


def _event(text="/status", message_type=MessageType.COMMAND, **kwargs):
    return MessageEvent(text=text, message_type=message_type, **kwargs)


@pytest.mark.parametrize("command", ["help", "whoami", "status"])
@pytest.mark.parametrize("message_type", [MessageType.TEXT, MessageType.COMMAND])
def test_allowed_commands_in_telegram_dm(command, message_type):
    event = _event(f"/{command}", message_type)
    assert _telegram_command_only_allowed(event, _source(), False)


@pytest.mark.parametrize("chat_type", ["group", "forum", "channel", "thread"])
def test_non_dm_telegram_input_is_rejected(chat_type):
    event = _event("/status")
    assert not _telegram_command_only_allowed(event, _source(chat_type), False)


@pytest.mark.parametrize("text", ["hello", "/new", "/terminal", "/status extra", "/help topic"])
def test_unapproved_or_argument_bearing_commands_are_rejected(text):
    event = _event(text)
    assert not _telegram_command_only_allowed(event, _source(), False)


def test_gateway_control_disabled_is_rejected():
    event = _event("/status")
    event.allow_gateway_control = False
    assert not _telegram_command_only_allowed(event, _source(), False)


@pytest.mark.parametrize("field,value", [
    ("media_urls", ["/tmp/photo.jpg"]),
    ("media_types", ["photo"]),
    ("media_filenames", ["photo.jpg"]),
    ("reply_to_message_id", "99"),
    ("reply_to_text", "previous message"),
    ("prompt_response", {"prompt_id": "p", "option_id": "o"}),
])
def test_command_with_attached_context_is_rejected(field, value):
    event = _event("/status", **{field: value})
    assert not _telegram_command_only_allowed(event, _source(), False)


def test_non_text_message_is_rejected():
    event = _event("/status", MessageType.PHOTO)
    assert not _telegram_command_only_allowed(event, _source(), False)


def test_internal_event_bypasses_telegram_user_policy():
    event = _event("internal notification")
    assert _telegram_command_only_allowed(event, _source("group"), True)


def test_event_marked_internal_bypasses_telegram_user_policy():
    event = _event("internal notification")
    event.internal = True
    assert _telegram_command_only_allowed(event, _source("group"), False)


def test_other_platforms_are_unaffected():
    event = _event("ordinary chat")
    source = SimpleNamespace(platform="discord", chat_type="group")
    assert _telegram_command_only_allowed(event, source, False)
