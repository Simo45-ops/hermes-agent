"""Adapter-level regression tests for Telegram command-only mode."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _adapter():
    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = PlatformConfig(
        enabled=True, token="fake-token", extra={"command_only_dm": True}
    )
    adapter._bot = MagicMock()
    adapter._bot.set_my_commands = AsyncMock()
    adapter._bot.delete_my_commands = AsyncMock()
    adapter._forum_command_registered = {-100123}
    adapter._forum_lock = asyncio.Lock()
    adapter._plugin_handler_native = None
    adapter._plugin_handlers_wired = {}
    adapter._core_handler_ids = set()
    return adapter


def _message(text="/help", chat_type="private", **overrides):
    values = dict(
        message_id=42,
        text=text,
        chat=SimpleNamespace(
            id=12345, type=chat_type, title="Test", is_forum=False
        ),
        from_user=SimpleNamespace(
            id=111, username="tester", full_name="Tester", is_bot=False
        ),
        message_thread_id=None,
        is_topic_message=False,
        caption=None,
        photo=None,
        video=None,
        animation=None,
        audio=None,
        voice=None,
        video_note=None,
        document=None,
        sticker=None,
        location=None,
        venue=None,
        contact=None,
        poll=None,
        dice=None,
        game=None,
        reply_to_message=None,
        reply_to_story=None,
        external_reply=None,
        forward_origin=None,
        forward_from=None,
        forward_from_chat=None,
        forward_date=None,
        media_group_id=None,
        business_connection_id=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "text", ["/help", "/whoami", "/status", "/status@test_bot", "/HELP"]
)
def test_raw_private_control_commands_pass_adapter_gate(text):
    adapter = _adapter()
    adapter._is_callback_user_authorized = lambda *a, **kw: True

    with patch("plugins.platforms.telegram.adapter.refresh_telegram_gates"):
        assert adapter._is_user_authorized_from_message(_message(text)) is True


@pytest.mark.parametrize(
    ("text", "chat_type"),
    [
        ("/status", "group"),
        ("/status", "supergroup"),
        ("/status", "channel"),
        ("/new", "private"),
        ("/terminal", "private"),
        ("/status extra", "private"),
        ("/help topic", "private"),
        ("ordinary text", "private"),
    ],
)
def test_raw_unapproved_or_non_private_messages_fail_adapter_gate(text, chat_type):
    adapter = _adapter()
    adapter._is_callback_user_authorized = lambda *a, **kw: True

    with patch("plugins.platforms.telegram.adapter.refresh_telegram_gates"):
        assert adapter._is_user_authorized_from_message(
            _message(text, chat_type)
        ) is False


@pytest.mark.parametrize(
    "field",
    [
        "caption", "photo", "video", "animation", "audio", "voice",
        "video_note", "document", "sticker", "location", "venue",
        "contact", "poll", "dice", "game", "reply_to_message",
        "reply_to_story", "external_reply", "forward_origin",
        "forward_from", "forward_from_chat", "forward_date",
        "media_group_id", "business_connection_id",
    ],
)
def test_raw_control_command_with_payload_or_context_is_rejected(field):
    adapter = _adapter()
    adapter._is_callback_user_authorized = lambda *a, **kw: True
    message = _message("/status", **{field: object()})

    with patch("plugins.platforms.telegram.adapter.refresh_telegram_gates"):
        assert adapter._is_user_authorized_from_message(message) is False


@pytest.mark.asyncio
async def test_inline_query_returns_empty_result_in_command_only_mode():
    adapter = _adapter()
    query = SimpleNamespace(answer=AsyncMock())

    await adapter._handle_inline_query(
        SimpleNamespace(inline_query=query), None
    )

    query.answer.assert_awaited_once_with([], cache_time=0, is_personal=True)


@pytest.mark.asyncio
async def test_callback_query_is_acknowledged_without_dispatch():
    adapter = _adapter()
    query = SimpleNamespace(answer=AsyncMock(), data="ea:once:123")

    await adapter._handle_callback_query(
        SimpleNamespace(callback_query=query), None
    )

    query.answer.assert_awaited_once_with(
        "Only /help, /whoami, and /status are enabled in private chats."
    )


@pytest.mark.asyncio
async def test_group_update_is_not_forwarded_and_stale_chat_menu_is_removed():
    adapter = _adapter()
    adapter._platform_event_handler = AsyncMock()
    message = _message("/status", "supergroup", chat=SimpleNamespace(
        id=-100123, type="supergroup", title="Test", is_forum=True
    ))
    update = SimpleNamespace(
        effective_message=message,
        effective_chat=message.chat,
        message_reaction=None,
        edited_message=None,
    )

    await adapter._on_platform_update(update, None)

    adapter._platform_event_handler.assert_not_awaited()
    adapter._bot.delete_my_commands.assert_awaited_once()
    assert -100123 not in adapter._forum_command_registered
    assert -100123 in adapter._command_only_group_menu_cleanup_attempted
    assert adapter._updates_dispatched_total == 1


@pytest.mark.asyncio
async def test_forum_menu_registration_is_disabled():
    adapter = _adapter()
    message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123, is_forum=True)
    )

    await adapter._ensure_forum_commands(message)

    adapter._bot.set_my_commands.assert_not_awaited()


def test_plugin_handler_rewire_retires_plugins_and_does_not_register_new_ones():
    adapter = _adapter()
    native = object()

    with patch("gateway.run_plugin_rewire.wire_platform_handlers") as wire:
        adapter._wire_plugin_handlers(native)

    wire.assert_called_once_with(adapter, native, [])


@pytest.mark.asyncio
async def test_command_menu_exposes_only_three_commands_in_private_chats():
    adapter = _adapter()
    menu = [
        ("help", "Help"),
        ("whoami", "Who am I"),
        ("status", "Status"),
        ("new", "New session"),
        ("terminal", "Terminal"),
    ]

    with patch(
        "hermes_cli.commands_platforms.telegram_bot_commands",
        return_value=menu,
    ):
        await adapter._register_command_menu()

    adapter._bot.set_my_commands.assert_awaited_once()
    commands = adapter._bot.set_my_commands.await_args.args[0]
    scope = adapter._bot.set_my_commands.await_args.kwargs["scope"]

    assert [command.command for command in commands] == [
        "help", "whoami", "status"
    ]
    assert type(scope).__name__ == "BotCommandScopeAllPrivateChats"

    # The existing forum override, default scope and group scope are removed.
    assert adapter._bot.delete_my_commands.await_count == 3
    assert adapter._forum_command_registered == set()
