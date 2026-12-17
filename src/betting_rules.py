"""Independent betting rules engine (Over/Under, H2H, blacklist, tour transition alerts)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.config import BettingConfig, DEFAULT_BETTING_CONFIG
from src.predict import MatchPrediction, PlayerSidePrediction, normalize_player_name


@dataclass(frozen=True)
class MarketLines:
    """Optional bookmaker lines and odds provided by the user (e.g. Winamax)."""

    player1_line: float | None = None
    player1_over_odds: float | None = None
    player1_under_odds: float | None = None

    player2_line: float | None = None
    player2_over_odds: float | None = None
    player2_under_odds: float | None = None

    global_line: float | None = None
    global_over_odds: float | None = None
    global_under_odds: float | None = None

    h2h_p1_odds: float | None = None
    h2h_p2_odds: float | None = None


@dataclass(frozen=True)
class BetDecision:
    """Single betting recommendation or explicit rejection notice."""

    market: str
    selection: str
    side: str
    action: str  # "BET" or "AVOID"
    stake_units: float
    margin: float
    odds: float | None
    reason: str
    blocked_by_blacklist: bool = False


@dataclass(frozen=True)
class BettingEvaluation:
    """Aggregated betting decisions, blacklist notices, and tour transition warnings."""

    decisions: list[BetDecision] = field(default_factory=list)
    blacklist_notices: list[str] = field(default_factory=list)
    transition_warnings: list[str] = field(default_factory=list)


def is_player_blacklisted(player_name: str, blacklist: Sequence[str]) -> bool:
    """Check accent/case-insensitively whether a player matches the Under blacklist."""
    norm_player = normalize_player_name(player_name)
    player_tokens = set(norm_player.split())

    for entry in blacklist:
        norm_entry = normalize_player_name(entry)
        if not norm_entry:
            continue
        if norm_player == norm_entry:
            return True
        entry_tokens = norm_entry.split()
        # Allow short blacklist entries like "Berrettini" or "Mpetshi Perricard"
        if len(entry_tokens) == 1 and entry_tokens[0] in player_tokens:
            return True
        if len(entry_tokens) > 1 and all(tok in player_tokens for tok in entry_tokens):
            return True
    return False


def evaluate_individual_market(
    player_name: str,
    predicted_aces: float,
    line: float,
    over_odds: float | None = None,
    under_odds: float | None = None,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
) -> BetDecision | None:
    """Evaluate individual Over / Under rules for a player against a bookmaker line."""
    over_margin = predicted_aces - line
    if over_margin >= config.over_stake_2u_margin:
        return BetDecision(
            market="Individual Over",
            selection=f"{player_name} Over {line:.1f}",
            side="OVER",
            action="BET",
            stake_units=2.0,
            margin=over_margin,
            odds=over_odds,
            reason=f"Marge +{over_margin:.2f} aces (>= +{config.over_stake_2u_margin:.1f})",
        )
    if over_margin >= config.over_stake_1u_margin:
        return BetDecision(
            market="Individual Over",
            selection=f"{player_name} Over {line:.1f}",
            side="OVER",
            action="BET",
            stake_units=1.0,
            margin=over_margin,
            odds=over_odds,
            reason=f"Marge +{over_margin:.2f} aces (>= +{config.over_stake_1u_margin:.1f})",
        )

    under_margin = line - predicted_aces
    if under_margin >= config.under_stake_1u_min_margin:
        if is_player_blacklisted(player_name, config.under_blacklist):
            return BetDecision(
                market="Individual Under",
                selection=f"{player_name} Under {line:.1f}",
                side="UNDER",
                action="AVOID",
                stake_units=0.0,
                margin=under_margin,
                odds=under_odds,
                blocked_by_blacklist=True,
                reason=(
                    f"Under descartat per llista negra de sacadors d'alta variància "
                    f"({player_name}, marge teòric +{under_margin:.2f} aces)."
                ),
            )

        if under_margin >= config.under_stake_2u_margin:
            return BetDecision(
                market="Individual Under",
                selection=f"{player_name} Under {line:.1f}",
                side="UNDER",
                action="BET",
                stake_units=2.0,
                margin=under_margin,
                odds=under_odds,
                reason=f"Marge +{under_margin:.2f} aces (>= +{config.under_stake_2u_margin:.1f})",
            )

        return BetDecision(
            market="Individual Under",
            selection=f"{player_name} Under {line:.1f}",
            side="UNDER",
            action="BET",
            stake_units=1.0,
            margin=under_margin,
            odds=under_odds,
            reason=f"Marge +{under_margin:.2f} aces (+{config.under_stake_1u_min_margin:.1f} a +2.4)",
        )

    return None


def evaluate_global_market(
    pred_j1: float,
    pred_j2: float,
    global_line: float,
    p1_name: str,
    p2_name: str,
    over_odds: float | None = None,
    under_odds: float | None = None,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
) -> BetDecision | None:
    """Evaluate total match aces Over (+1.5/+2.5) and Under (+5.0) rules."""
    total_pred = pred_j1 + pred_j2
    over_margin = total_pred - global_line
    if over_margin >= config.over_stake_2u_margin:
        return BetDecision(
            market="Global Over",
            selection=f"Total Partit Over {global_line:.1f}",
            side="OVER",
            action="BET",
            stake_units=2.0,
            margin=over_margin,
            odds=over_odds,
            reason=f"Marge global +{over_margin:.2f} aces (>= +{config.over_stake_2u_margin:.1f})",
        )
    if over_margin >= config.over_stake_1u_margin:
        return BetDecision(
            market="Global Over",
            selection=f"Total Partit Over {global_line:.1f}",
            side="OVER",
            action="BET",
            stake_units=1.0,
            margin=over_margin,
            odds=over_odds,
            reason=f"Marge global +{over_margin:.2f} aces (>= +{config.over_stake_1u_margin:.1f})",
        )

    under_margin = global_line - total_pred
    if under_margin >= config.global_under_min_margin:
        blacklisted_in_match = [
            name for name in (p1_name, p2_name) if is_player_blacklisted(name, config.under_blacklist)
        ]
        caution = (
            f" | Precaució: sacador d'alta variància ({', '.join(blacklisted_in_match)})"
            if blacklisted_in_match
            else ""
        )
        return BetDecision(
            market="Global Under",
            selection=f"Total Partit Under {global_line:.1f}",
            side="UNDER",
            action="BET",
            stake_units=config.global_under_stake,
            margin=under_margin,
            odds=under_odds,
            reason=f"Marge global +{under_margin:.2f} aces (>= +{config.global_under_min_margin:.1f}){caution}",
        )

    return None


def evaluate_h2h_market(
    p1_name: str,
    pred_p1: float,
    odds_p1: float | None,
    p2_name: str,
    pred_p2: float,
    odds_p2: float | None,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
) -> list[BetDecision]:
    """Evaluate H2H (most aces) rules: close-match underdog value & hidden favorite."""
    decisions: list[BetDecision] = []

    sides = (
        (p1_name, pred_p1, odds_p1, p2_name, pred_p2),
        (p2_name, pred_p2, odds_p2, p1_name, pred_p1),
    )
    for name, pred, odds, opp_name, opp_pred in sides:
        if odds is None:
            continue

        # 1. Hidden favorite: predicted >= +2.5 aces over opponent with odds 1.80-2.20
        lead_margin = pred - opp_pred
        if (
            lead_margin >= config.h2h_hidden_fav_min_margin
            and config.h2h_hidden_fav_min_odds <= odds <= config.h2h_hidden_fav_max_odds
        ):
            decisions.append(
                BetDecision(
                    market="H2H Favorit Ocult",
                    selection=f"{name} més aces vs {opp_name}",
                    side="H2H",
                    action="BET",
                    stake_units=config.h2h_hidden_fav_stake,
                    margin=lead_margin,
                    odds=odds,
                    reason=(
                        f"Favorit ocult: avantatge projectat +{lead_margin:.2f} aces "
                        f"a quota {odds:.2f} ({config.h2h_hidden_fav_min_odds:.2f}–{config.h2h_hidden_fav_max_odds:.2f})"
                    ),
                )
            )
            continue

        # 2. Underdog in close matchup (opponent leads by <= 1.5 aces, or underdog leads)
        deficit = opp_pred - pred
        if deficit <= config.h2h_close_max_margin:
            if odds > config.h2h_extreme_min_odds:
                decisions.append(
                    BetDecision(
                        market="H2H Underdog Extrem",
                        selection=f"{name} més aces vs {opp_name}",
                        side="H2H",
                        action="BET",
                        stake_units=config.h2h_extreme_stake,
                        margin=-deficit,
                        odds=odds,
                        reason=(
                            f"Quota extrema {odds:.2f} (> {config.h2h_extreme_min_odds:.2f}) "
                            f"amb diferència {deficit:+.2f} aces (<= {config.h2h_close_max_margin:.1f})"
                        ),
                    )
                )
            elif odds > config.h2h_underdog_min_odds:
                decisions.append(
                    BetDecision(
                        market="H2H Underdog",
                        selection=f"{name} més aces vs {opp_name}",
                        side="H2H",
                        action="BET",
                        stake_units=config.h2h_underdog_stake,
                        margin=-deficit,
                        odds=odds,
                        reason=(
                            f"Quota underdog {odds:.2f} (> {config.h2h_underdog_min_odds:.2f}) "
                            f"amb diferència {deficit:+.2f} aces (<= {config.h2h_close_max_margin:.1f})"
                        ),
                    )
                )

    return decisions


def evaluate_transition_warnings(
    sides: Sequence[PlayerSidePrediction],
    surface_type: str,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
) -> list[str]:
    """Generate tour transition alerts when a player lacks recent sample (> 14 days) on surface/indoor."""
    warnings: list[str] = []
    for side in sides:
        if side.surface_type_matches == 0 or side.days_since_last_match is None:
            warnings.append(
                f"⚠️ Transició de gira ({side.canonical_name}): sense mostra recent en {surface_type}."
            )
        elif side.days_since_last_match > config.transition_warning_days:
            warnings.append(
                f"⚠️ Transició de gira ({side.canonical_name}): {side.days_since_last_match} dies "
                f"sense jugar en {surface_type} (últim: {side.last_match_on_surface_date}; "
                f"llindar > {config.transition_warning_days} dies)."
            )
    return warnings


def evaluate_betting_opportunities(
    prediction: MatchPrediction,
    lines: MarketLines | None = None,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
) -> BettingEvaluation:
    """Evaluate all configured betting rules for a MatchPrediction and optional MarketLines."""
    transition_warnings = evaluate_transition_warnings(
        sides=(prediction.player1, prediction.player2),
        surface_type=prediction.surface_type,
        config=config,
    )

    decisions: list[BetDecision] = []
    blacklist_notices: list[str] = []

    if lines is not None:
        if lines.player1_line is not None:
            d1 = evaluate_individual_market(
                player_name=prediction.player1.canonical_name,
                predicted_aces=prediction.player1.predicted_aces,
                line=lines.player1_line,
                over_odds=lines.player1_over_odds,
                under_odds=lines.player1_under_odds,
                config=config,
            )
            if d1 is not None:
                decisions.append(d1)
                if d1.blocked_by_blacklist:
                    blacklist_notices.append(d1.reason)

        if lines.player2_line is not None:
            d2 = evaluate_individual_market(
                player_name=prediction.player2.canonical_name,
                predicted_aces=prediction.player2.predicted_aces,
                line=lines.player2_line,
                over_odds=lines.player2_over_odds,
                under_odds=lines.player2_under_odds,
                config=config,
            )
            if d2 is not None:
                decisions.append(d2)
                if d2.blocked_by_blacklist:
                    blacklist_notices.append(d2.reason)

        if lines.global_line is not None:
            dg = evaluate_global_market(
                pred_j1=prediction.player1.predicted_aces,
                pred_j2=prediction.player2.predicted_aces,
                global_line=lines.global_line,
                p1_name=prediction.player1.canonical_name,
                p2_name=prediction.player2.canonical_name,
                over_odds=lines.global_over_odds,
                under_odds=lines.global_under_odds,
                config=config,
            )
            if dg is not None:
                decisions.append(dg)

        if lines.h2h_p1_odds is not None or lines.h2h_p2_odds is not None:
            decisions.extend(
                evaluate_h2h_market(
                    p1_name=prediction.player1.canonical_name,
                    pred_p1=prediction.player1.predicted_aces,
                    odds_p1=lines.h2h_p1_odds,
                    p2_name=prediction.player2.canonical_name,
                    pred_p2=prediction.player2.predicted_aces,
                    odds_p2=lines.h2h_p2_odds,
                    config=config,
                )
            )

    return BettingEvaluation(
        decisions=decisions,
        blacklist_notices=blacklist_notices,
        transition_warnings=transition_warnings,
    )
