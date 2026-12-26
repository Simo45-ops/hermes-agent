"""Gateway command help rendering tests."""

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _make_event(text: str, platform: Platform) -> MessageEvent:
    return MessageEvent(
        text=text,
        source=SessionSource(
            platform=platform,
            chat_id="chat-1",
            user_id="user-1",
            user_name="tester",
            chat_type="dm",
        ),
    )


def _make_runner(*, command_only_dm=False):
    from types import SimpleNamespace
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(
        multiplex_profiles=False,
        platforms={
            Platform.TELEGRAM: SimpleNamespace(
                extra={"command_only_dm": command_only_dm}
            )
        },
    )
    return runner


@pytest.mark.asyncio
async def test_help_sanitizes_slash_command_mentions_for_telegram(monkeypatch):
    """Telegram help output must not expose invalid uppercase/hyphenated slashes."""
    monkeypatch.setattr(
        "agent.skill_commands.get_skill_commands",
        lambda: {
            "/Linear": {"description": "Open Linear"},
            "/Custom-Thing": {"description": "Run a custom thing"},
        },
    )

    result = await _make_runner()._handle_help_command(
        _make_event("/help", Platform.TELEGRAM)
    )

    assert "`/linear`" in result
    assert "`/custom_thing`" in result
    assert "`/Linear`" not in result
    assert "`/Custom-Thing`" not in result


@pytest.mark.asyncio
async def test_commands_sanitizes_slash_command_mentions_for_telegram(monkeypatch):
    """Paginated Telegram /help <page> output uses Telegram-valid slash mentions."""
    monkeypatch.setattr(
        "agent.skill_commands.get_skill_commands",
        lambda: {"/Linear": {"description": "Open Linear"}},
    )

    result = await _make_runner()._handle_help_command(
        _make_event("/help 999", Platform.TELEGRAM)
    )

    assert "`/linear`" in result
    assert "`/Linear`" not in result






@pytest.mark.asyncio
async def test_command_only_telegram_whoami_hides_admin_and_extra_permissions():
    runner = _make_runner(command_only_dm=True)
    extra = runner.config.platforms[Platform.TELEGRAM].extra
    extra["allow_admin_from"] = ["user-1"]
    extra["user_allowed_commands"] = ["restart", "exec"]

    result = await runner._handle_whoami_command(
        _make_event("/whoami", Platform.TELEGRAM)
    )

    assert "/help" in result
    assert "/whoami" in result
    assert "/status" in result
    assert "/restart" not in result
    assert "/exec" not in result
    assert "admin" not in result.lower()

@pytest.mark.asyncio
async def test_command_only_telegram_help_shows_only_allowed_commands():
    result = await _make_runner(command_only_dm=True)._handle_help_command(
        _make_event("/help", Platform.TELEGRAM)
    )

    assert "`/help`" in result
    assert "`/whoami`" in result
    assert "`/status`" in result
    assert "/help skills" not in result
    assert "/stop" not in result


@pytest.mark.asyncio
async def test_command_only_telegram_help_rejects_arguments():
    result = await _make_runner(command_only_dm=True)._handle_help_command(
        _make_event("/help skills", Platform.TELEGRAM)
    )

    assert result == "Only the argument-free /help command is available."
    assert "/help skills" not in result
