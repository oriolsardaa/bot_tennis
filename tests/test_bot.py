"""Tests for Telegram bot command parsing, HTML escaping safety, and error reporting."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest

from src.betting_rules import BettingEvaluation
from src.bot import (
    create_bot,
    escape_html,
    format_error_html,
    format_prediction_html,
    parse_aces_command,
)
from src.predict import MatchPrediction, PlayerNotFoundError, PlayerSidePrediction


def test_escape_html_and_telegram_html_safety():
    raw = "Test_Player <script>alert(1)</script> & Hard_I"
    escaped = escape_html(raw)
    assert "&lt;script&gt;" in escaped
    assert "&amp;" in escaped
    assert "<script>" not in escaped

    pred = MatchPrediction(
        player1=PlayerSidePrediction(
            query_name="A_1 <test>",
            canonical_name="Player_A <1>",
            predicted_aces=8.4,
            predicted_ace_rate=0.12,
            expected_svpt=70.0,
            height_cm=190.0,
            hand="R",
            surface_type_matches=0,
            ace_history_source="player_surface",
            svpt_history_source="player_surface",
            last_match_on_surface_date=None,
            days_since_last_match=None,
            ace_rate_15=0.11,
            ace_rate_5=0.12,
            allowed_rate_15=0.08,
            allowed_rate_5=0.08,
            svpt_15=70.0,
            svpt_5=70.0,
        ),
        player2=PlayerSidePrediction(
            query_name="B_2",
            canonical_name="Player_B & Co",
            predicted_aces=5.2,
            predicted_ace_rate=0.075,
            expected_svpt=70.0,
            height_cm=185.0,
            hand="L",
            surface_type_matches=8,
            ace_history_source="player_surface_type",
            svpt_history_source="player_surface_type",
            last_match_on_surface_date="2026-11-10",
            days_since_last_match=6,
            ace_rate_15=0.075,
            ace_rate_5=0.08,
            allowed_rate_15=0.09,
            allowed_rate_5=0.09,
            svpt_15=70.0,
            svpt_5=70.0,
        ),
        surface="Hard",
        indoor=1,
        surface_type="Hard_I",
        best_of=3,
        total_games=22.5,
        total_predicted_aces=13.6,
        reference_date="2026-11-16",
        dataset_max_date="2026-11-16",
        warnings=["Sense historial de Player_A <1> en Hard_I."],
    )
    ev = BettingEvaluation(transition_warnings=["⚠️ Transició <Hard_I> _test_"])
    msg = format_prediction_html(pred, ev)

    # Validate well-formed Telegram HTML subset (parseable as XML inside root wrapper)
    ET.fromstring(f"<root>{msg}</root>")
    assert "Hard_I" in msg
    assert "Player_A &lt;1&gt;" in msg
    assert "Player_B &amp; Co" in msg

    err = format_error_html("Error <Hard_I>", "Detall _amb_ <simbols>", ["Alcaraz <1>", "Sinner_2"])
    ET.fromstring(f"<root>{err}</root>")


def test_parse_aces_command_core_and_optional_lines():
    core, lines = parse_aces_command("/aces Jannik Sinner, Carlos Alcaraz, Hard, 0, 3, 22.5")
    assert core == {
        "player1": "Jannik Sinner",
        "player2": "Carlos Alcaraz",
        "surface": "Hard",
        "indoor": 0,
        "best_of": 3,
        "total_games": 22.5,
    }
    assert lines is None

    core2, lines2 = parse_aces_command(
        "/analitza@OracleBot Sinner, Alcaraz, hard, 1, 3, 21.5, l1=8.5, l2=5.5, lt=14.5, h1=1.95, h2=1.85"
    )
    assert core2["indoor"] == 1
    assert lines2 is not None
    assert lines2.player1_line == 8.5
    assert lines2.player2_line == 5.5
    assert lines2.global_line == 14.5
    assert lines2.h2h_p1_odds == 1.95
    assert lines2.h2h_p2_odds == 1.85

    with pytest.raises(ValueError):
        parse_aces_command("/aces Sinner, Alcaraz")


def test_bot_handler_returns_real_error_instead_of_generic_failure(monkeypatch):
    class _FakeTeleBot:
        def __init__(self, token, parse_mode=None):
            self.message_handlers = []
            self.replies = []

        def message_handler(self, commands=None):
            def decorator(fn):
                self.message_handlers.append(
                    {"function": fn, "filters": {"commands": commands or []}}
                )
                return fn
            return decorator

        def reply_to(self, msg, text, parse_mode=None):
            self.replies.append((text, parse_mode))

    class _StubPredictor:
        def predict_match(self, **kwargs):
            raise PlayerNotFoundError("Cerundolo", ["Francisco Cerundolo", "Juan Manuel Cerundolo"], ambiguous=True)

    monkeypatch.setattr("src.bot.telebot.TeleBot", _FakeTeleBot)
    bot = create_bot(token="unit-test-placeholder", allowed_chat_ids=(999,), predictor=_StubPredictor())

    aces_handler = next(
        h["function"] for h in bot.message_handlers if "aces" in h["filters"].get("commands", [])
    )

    msg = SimpleNamespace(
        chat=SimpleNamespace(id=999),
        text="/aces Cerundolo, Alcaraz, Hard, 0, 3, 22.5",
    )
    aces_handler(msg)

    assert len(bot.replies) == 1
    text, parse_mode = bot.replies[0]
    assert parse_mode == "HTML"
    assert "Francisco Cerundolo" in text
    assert "Juan Manuel Cerundolo" in text
    assert "Error intern" not in text
