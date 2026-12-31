"""Tests for independent betting rules (Over/Under, H2H, blacklist, transition alerts)."""

from __future__ import annotations

import pytest

from src.betting_rules import (
    MarketLines,
    evaluate_betting_opportunities,
    evaluate_global_market,
    evaluate_h2h_market,
    evaluate_individual_market,
)
from src.config import DEFAULT_BETTING_CONFIG
from src.predict import MatchPrediction, PlayerSidePrediction


def _make_side(
    name: str,
    aces: float,
    matches: int = 10,
    days_since: int | None = 5,
    last_date: str | None = "2026-11-10",
) -> PlayerSidePrediction:
    return PlayerSidePrediction(
        query_name=name,
        canonical_name=name,
        predicted_aces=aces,
        predicted_ace_rate=0.10,
        expected_svpt=aces / 0.10 if aces > 0 else 70.0,
        height_cm=190.0,
        hand="R",
        surface_type_matches=matches,
        ace_history_source="player_surface_type",
        svpt_history_source="player_surface_type",
        last_match_on_surface_date=last_date,
        days_since_last_match=days_since,
        ace_rate_15=0.10,
        ace_rate_5=0.10,
        allowed_rate_15=0.08,
        allowed_rate_5=0.08,
        svpt_15=70.0,
        svpt_5=70.0,
    )


def test_individual_over_and_under_stakes():
    over_1u = evaluate_individual_market("Jannik Sinner", predicted_aces=9.0, line=7.5)
    assert over_1u is not None and over_1u.action == "BET" and over_1u.side == "OVER" and over_1u.stake_units == 1.0

    over_2u = evaluate_individual_market("Jannik Sinner", predicted_aces=10.0, line=7.5)
    assert over_2u is not None and over_2u.action == "BET" and over_2u.side == "OVER" and over_2u.stake_units == 2.0

    under_1u = evaluate_individual_market("Carlos Alcaraz", predicted_aces=5.5, line=7.5)
    assert under_1u is not None and under_1u.action == "BET" and under_1u.side == "UNDER" and under_1u.stake_units == 1.0

    under_2u = evaluate_individual_market("Carlos Alcaraz", predicted_aces=4.5, line=7.5)
    assert under_2u is not None and under_2u.action == "BET" and under_2u.side == "UNDER" and under_2u.stake_units == 2.0


@pytest.mark.parametrize(
    "blacklisted_player",
    [
        "Matteo Berrettini",
        "Brandon Nakashima",
        "Giovanni Mpetshi Perricard",
        "Jan-Lennard Struff",
        "Alexander Zverev",
    ],
)
def test_under_blacklist_emits_explicit_rejection_notice(blacklisted_player):
    dec = evaluate_individual_market(blacklisted_player, predicted_aces=8.0, line=11.5)
    assert dec is not None
    assert dec.action == "AVOID"
    assert dec.stake_units == 0.0
    assert dec.blocked_by_blacklist is True
    assert "llista negra" in dec.reason.lower()
    assert blacklisted_player in dec.reason


def test_global_under_and_h2h_rules():
    # Global Under requires >= +5.0 margin
    no_bet = evaluate_global_market(5.0, 5.0, global_line=14.5, p1_name="A", p2_name="B")
    assert no_bet is None

    bet_under = evaluate_global_market(5.0, 4.5, global_line=14.5, p1_name="A", p2_name="B")
    assert bet_under is not None and bet_under.side == "UNDER" and bet_under.stake_units == 1.0

    # H2H underdog > 3.00 with diff <= 1.5 -> 0.5U
    h2h_dog = evaluate_h2h_market("Fav", 8.5, 1.35, "Dog", 7.3, 3.20)
    assert len(h2h_dog) == 1
    assert h2h_dog[0].stake_units == 0.5

    # H2H extreme odds > 8.00 with diff <= 1.5 -> 0.2U
    h2h_ext = evaluate_h2h_market("Fav", 8.5, 1.08, "Longshot", 7.5, 9.00)
    assert len(h2h_ext) == 1
    assert h2h_ext[0].stake_units == 0.2

    # H2H hidden favorite >= +2.5 and odds 1.80-2.20 -> 1.0U
    h2h_hf = evaluate_h2h_market("HiddenFav", 10.5, 1.95, "Opp", 7.5, 1.85)
    assert len(h2h_hf) == 1
    assert h2h_hf[0].selection.startswith("HiddenFav")
    assert h2h_hf[0].stake_units == 1.0


def test_transition_warnings_and_full_evaluation():
    pred = MatchPrediction(
        player1=_make_side("Alexander Zverev", 8.0, matches=5, days_since=21, last_date="2026-10-20"),
        player2=_make_side("Daniel Merida", 5.0, matches=0, days_since=None, last_date=None),
        surface="Hard",
        indoor=1,
        surface_type="Hard_I",
        best_of=3,
        total_games=22.5,
        total_predicted_aces=13.0,
        reference_date="2026-11-10",
        dataset_max_date="2026-11-10",
    )
    lines = MarketLines(player1_line=11.5, player2_line=3.0)
    ev = evaluate_betting_opportunities(pred, lines=lines, config=DEFAULT_BETTING_CONFIG)

    assert len(ev.transition_warnings) == 2
    assert len(ev.blacklist_notices) == 1
    assert any(d.action == "AVOID" and d.blocked_by_blacklist for d in ev.decisions)
    assert any(d.action == "BET" and d.side == "OVER" and d.stake_units == 1.0 for d in ev.decisions)
