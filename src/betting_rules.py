"""Independent betting rules engine: calibrated +EV% sizing, V2 margin fallback, blacklist, transitions."""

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
    model_prob: float | None = None
    implied_prob: float | None = None
    ev_pct: float | None = None
    push_prob: float | None = None


@dataclass(frozen=True)
class BettingEvaluation:
    """Aggregated betting decisions, blacklist notices, and tour transition warnings."""

    decisions: list[BetDecision] = field(default_factory=list)
    blacklist_notices: list[str] = field(default_factory=list)
    transition_warnings: list[str] = field(default_factory=list)


def compute_implied_prob(odds: float) -> float:
    """Return break-even implied probability for decimal odds > 1."""
    if odds <= 1.0:
        raise ValueError(f"Quota decimal invàlida ({odds}); ha de ser > 1.0.")
    return 1.0 / float(odds)


def compute_ev_pct(prob: float, odds: float, prob_push: float = 0.0) -> float:
    """Expected value per unit staked: p_win * (odds - 1) - p_loss (push refunds stake)."""
    if odds <= 1.0:
        raise ValueError(f"Quota decimal invàlida ({odds}); ha de ser > 1.0.")
    p_win = min(max(float(prob), 0.0), 1.0)
    p_push = min(max(float(prob_push), 0.0), 1.0 - p_win)
    p_loss = max(0.0, 1.0 - p_win - p_push)
    return float(p_win * (float(odds) - 1.0) - p_loss)


def compute_ev_stake_units(
    prob: float,
    odds: float,
    ev_pct: float,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
    prob_push: float = 0.0,
) -> float:
    """Conservative EV-tier + fractional Kelly unit sizing (1U = 1% bankroll assumption)."""
    if ev_pct < config.min_ev_pct or odds <= 1.0:
        return 0.0

    # Tier ceiling from calibrated EV%
    if ev_pct >= config.ev_stake_2u_threshold:
        tier_cap = config.max_stake_units if odds <= 3.00 else config.max_longshot_stake_units
    elif ev_pct >= config.ev_stake_1u_threshold:
        tier_cap = 1.0
    else:
        tier_cap = 0.5

    b = float(odds) - 1.0
    p_win = min(max(float(prob), 0.0), 1.0)
    p_push = min(max(float(prob_push), 0.0), 1.0 - p_win)
    p_loss = max(0.0, 1.0 - p_win - p_push)
    full_kelly = max(0.0, (b * p_win - p_loss) / b)
    kelly_units = full_kelly * float(config.kelly_fraction) * 100.0

    raw_stake = min(tier_cap, kelly_units, float(config.max_stake_units))
    if odds > 3.00:
        raw_stake = min(raw_stake, float(config.max_longshot_stake_units))

    return float(max(0.1, round(raw_stake, 1)))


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
        if len(entry_tokens) == 1 and entry_tokens[0] in player_tokens:
            return True
        if len(entry_tokens) > 1 and all(tok in player_tokens for tok in entry_tokens):
            return True
    return False


def _pick_best_ev_ou(
    market_prefix: str,
    selection_prefix: str,
    predicted_aces: float,
    line: float,
    over_odds: float | None,
    under_odds: float | None,
    probs: tuple[float, float, float] | None,
    config: BettingConfig,
    blacklist_player: str | None = None,
    global_caution: str = "",
) -> BetDecision | None:
    """Evaluate Over/Under using calibrated probabilities and +EV% when odds and probs are present."""
    if probs is None:
        return None
    p_over, p_under, p_push = probs
    candidates: list[BetDecision] = []

    if over_odds is not None and over_odds > 1.0:
        imp_over = compute_implied_prob(over_odds)
        ev_over = compute_ev_pct(p_over, over_odds, prob_push=p_push)
        if ev_over >= config.min_ev_pct:
            stake = compute_ev_stake_units(p_over, over_odds, ev_over, config=config, prob_push=p_push)
            candidates.append(
                BetDecision(
                    market=f"{market_prefix} Over",
                    selection=f"{selection_prefix} Over {line:.1f}",
                    side="OVER",
                    action="BET",
                    stake_units=stake,
                    margin=predicted_aces - line,
                    odds=over_odds,
                    model_prob=p_over,
                    implied_prob=imp_over,
                    ev_pct=ev_over,
                    push_prob=p_push,
                    reason=(
                        f"P(Over)={p_over*100:.1f}% vs impl {imp_over*100:.1f}% | "
                        f"EV {ev_over*100:+.1f}% | marge {predicted_aces - line:+.2f}"
                    ),
                )
            )

    if under_odds is not None and under_odds > 1.0:
        imp_under = compute_implied_prob(under_odds)
        ev_under = compute_ev_pct(p_under, under_odds, prob_push=p_push)
        if ev_under >= config.min_ev_pct:
            if blacklist_player and is_player_blacklisted(blacklist_player, config.under_blacklist):
                candidates.append(
                    BetDecision(
                        market=f"{market_prefix} Under",
                        selection=f"{selection_prefix} Under {line:.1f}",
                        side="UNDER",
                        action="AVOID",
                        stake_units=0.0,
                        margin=line - predicted_aces,
                        odds=under_odds,
                        model_prob=p_under,
                        implied_prob=imp_under,
                        ev_pct=ev_under,
                        push_prob=p_push,
                        blocked_by_blacklist=True,
                        reason=(
                            f"Under descartat per llista negra de sacadors d'alta variància "
                            f"({blacklist_player}, P(Under)={p_under*100:.1f}%, EV teòric {ev_under*100:+.1f}%)."
                        ),
                    )
                )
            else:
                stake = compute_ev_stake_units(p_under, under_odds, ev_under, config=config, prob_push=p_push)
                candidates.append(
                    BetDecision(
                        market=f"{market_prefix} Under",
                        selection=f"{selection_prefix} Under {line:.1f}",
                        side="UNDER",
                        action="BET",
                        stake_units=stake,
                        margin=line - predicted_aces,
                        odds=under_odds,
                        model_prob=p_under,
                        implied_prob=imp_under,
                        ev_pct=ev_under,
                        push_prob=p_push,
                        reason=(
                            f"P(Under)={p_under*100:.1f}% vs impl {imp_under*100:.1f}% | "
                            f"EV {ev_under*100:+.1f}% | marge {line - predicted_aces:+.2f}{global_caution}"
                        ),
                    )
                )

    if not candidates:
        return None
    # Prefer highest EV% candidate (if blocked under vs valid over, pick valid BET with highest EV)
    bet_candidates = [c for c in candidates if c.action == "BET"]
    pool = bet_candidates if bet_candidates else candidates
    return max(pool, key=lambda d: (d.ev_pct if d.ev_pct is not None else -1.0))


def evaluate_individual_market(
    player_name: str,
    predicted_aces: float,
    line: float,
    over_odds: float | None = None,
    under_odds: float | None = None,
    config: BettingConfig = DEFAULT_BETTING_CONFIG,
    probs: tuple[float, float, float] | None = None,
) -> BetDecision | None:
    """Evaluate individual Over / Under: calibrated +EV% when odds+probs provided, else V2 margins."""
    has_odds = (over_odds is not None) or (under_odds is not None)
    if has_odds and probs is not None:
        return _pick_best_ev_ou(
            market_prefix="Individual",
            selection_prefix=player_name,
            predicted_aces=predicted_aces,
            line=line,
            over_odds=over_odds,
            under_odds=under_odds,
            probs=probs,
            config=config,
            blacklist_player=player_name,
        )

    p_over = probs[0] if probs is not None else None
    p_under = probs[1] if probs is not None else None
    p_push = probs[2] if probs is not None else None

    over_margin = predicted_aces - line
    if over_margin >= config.over_stake_2u_margin:
        p_txt = f" | P(Over)={p_over*100:.1f}%" if p_over is not None else ""
        return BetDecision(
            market="Individual Over",
            selection=f"{player_name} Over {line:.1f}",
            side="OVER",
            action="BET",
            stake_units=2.0,
            margin=over_margin,
            odds=over_odds,
            model_prob=p_over,
            push_prob=p_push,
            reason=f"Marge +{over_margin:.2f} aces (>= +{config.over_stake_2u_margin:.1f}){p_txt}",
        )
    if over_margin >= config.over_stake_1u_margin:
        p_txt = f" | P(Over)={p_over*100:.1f}%" if p_over is not None else ""
        return BetDecision(
            market="Individual Over",
            selection=f"{player_name} Over {line:.1f}",
            side="OVER",
            action="BET",
            stake_units=1.0,
            margin=over_margin,
            odds=over_odds,
            model_prob=p_over,
            push_prob=p_push,
            reason=f"Marge +{over_margin:.2f} aces (>= +{config.over_stake_1u_margin:.1f}){p_txt}",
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
                model_prob=p_under,
                push_prob=p_push,
                blocked_by_blacklist=True,
                reason=(
                    f"Under descartat per llista negra de sacadors d'alta variància "
                    f"({player_name}, marge teòric +{under_margin:.2f} aces)."
                ),
            )

        p_txt = f" | P(Under)={p_under*100:.1f}%" if p_under is not None else ""
        if under_margin >= config.under_stake_2u_margin:
            return BetDecision(
                market="Individual Under",
                selection=f"{player_name} Under {line:.1f}",
                side="UNDER",
                action="BET",
                stake_units=2.0,
                margin=under_margin,
                odds=under_odds,
                model_prob=p_under,
                push_prob=p_push,
                reason=f"Marge +{under_margin:.2f} aces (>= +{config.under_stake_2u_margin:.1f}){p_txt}",
            )

        return BetDecision(
            market="Individual Under",
            selection=f"{player_name} Under {line:.1f}",
            side="UNDER",
            action="BET",
            stake_units=1.0,
            margin=under_margin,
            odds=under_odds,
            model_prob=p_under,
            push_prob=p_push,
            reason=f"Marge +{under_margin:.2f} aces (+{config.under_stake_1u_min_margin:.1f} a +2.4){p_txt}",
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
    probs: tuple[float, float, float] | None = None,
) -> BetDecision | None:
    """Evaluate total match aces: calibrated +EV% when odds+probs provided, else V2 margins."""
    total_pred = pred_j1 + pred_j2
    blacklisted_in_match = [
        name for name in (p1_name, p2_name) if is_player_blacklisted(name, config.under_blacklist)
    ]
    caution = (
        f" | Precaució: sacador d'alta variància ({', '.join(blacklisted_in_match)})"
        if blacklisted_in_match
        else ""
    )

    has_odds = (over_odds is not None) or (under_odds is not None)
    if has_odds and probs is not None:
        return _pick_best_ev_ou(
            market_prefix="Global",
            selection_prefix="Total Partit",
            predicted_aces=total_pred,
            line=global_line,
            over_odds=over_odds,
            under_odds=under_odds,
            probs=probs,
            config=config,
            blacklist_player=None,
            global_caution=caution,
        )

    p_over = probs[0] if probs is not None else None
    p_under = probs[1] if probs is not None else None
    p_push = probs[2] if probs is not None else None

    over_margin = total_pred - global_line
    if over_margin >= config.over_stake_2u_margin:
        p_txt = f" | P(Over)={p_over*100:.1f}%" if p_over is not None else ""
        return BetDecision(
            market="Global Over",
            selection=f"Total Partit Over {global_line:.1f}",
            side="OVER",
            action="BET",
            stake_units=2.0,
            margin=over_margin,
            odds=over_odds,
            model_prob=p_over,
            push_prob=p_push,
            reason=f"Marge global +{over_margin:.2f} aces (>= +{config.over_stake_2u_margin:.1f}){p_txt}",
        )
    if over_margin >= config.over_stake_1u_margin:
        p_txt = f" | P(Over)={p_over*100:.1f}%" if p_over is not None else ""
        return BetDecision(
            market="Global Over",
            selection=f"Total Partit Over {global_line:.1f}",
            side="OVER",
            action="BET",
            stake_units=1.0,
            margin=over_margin,
            odds=over_odds,
            model_prob=p_over,
            push_prob=p_push,
            reason=f"Marge global +{over_margin:.2f} aces (>= +{config.over_stake_1u_margin:.1f}){p_txt}",
        )

    under_margin = global_line - total_pred
    if under_margin >= config.global_under_min_margin:
        p_txt = f" | P(Under)={p_under*100:.1f}%" if p_under is not None else ""
        return BetDecision(
            market="Global Under",
            selection=f"Total Partit Under {global_line:.1f}",
            side="UNDER",
            action="BET",
            stake_units=config.global_under_stake,
            margin=under_margin,
            odds=under_odds,
            model_prob=p_under,
            push_prob=p_push,
            reason=f"Marge global +{under_margin:.2f} aces (>= +{config.global_under_min_margin:.1f}){p_txt}{caution}",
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
    prob_p1_gt_p2: float | None = None,
    prob_p2_gt_p1: float | None = None,
    prob_tie: float = 0.0,
) -> list[BetDecision]:
    """Evaluate H2H (most aces): calibrated +EV% when probabilities provided, else V2 margin rules."""
    decisions: list[BetDecision] = []

    if prob_p1_gt_p2 is not None and prob_p2_gt_p1 is not None:
        non_tie = prob_p1_gt_p2 + prob_p2_gt_p1
        sides = (
            (p1_name, pred_p1, odds_p1, p2_name, pred_p2, prob_p1_gt_p2),
            (p2_name, pred_p2, odds_p2, p1_name, pred_p1, prob_p2_gt_p1),
        )
        for name, pred, odds, opp_name, opp_pred, p_win in sides:
            if odds is None or odds <= 1.0:
                continue
            imp = compute_implied_prob(odds)
            ev = compute_ev_pct(p_win, odds, prob_push=prob_tie)
            if ev >= config.min_ev_pct:
                p_2way = (p_win / non_tie) if non_tie > 0 else p_win
                stake = compute_ev_stake_units(p_win, odds, ev, config=config, prob_push=prob_tie)
                decisions.append(
                    BetDecision(
                        market="H2H +EV",
                        selection=f"{name} més aces vs {opp_name}",
                        side="H2H",
                        action="BET",
                        stake_units=stake,
                        margin=pred - opp_pred,
                        odds=odds,
                        model_prob=p_2way,
                        implied_prob=imp,
                        ev_pct=ev,
                        push_prob=prob_tie,
                        reason=(
                            f"P(guanya)={p_2way*100:.1f}% (empat {prob_tie*100:.1f}%) "
                            f"vs impl {imp*100:.1f}% | EV {ev*100:+.1f}%"
                        ),
                    )
                )
        return decisions

    # V2 margin fallback (used when calibrated H2H probabilities are not supplied)
    sides_v2 = (
        (p1_name, pred_p1, odds_p1, p2_name, pred_p2),
        (p2_name, pred_p2, odds_p2, p1_name, pred_p1),
    )
    for name, pred, odds, opp_name, opp_pred in sides_v2:
        if odds is None:
            continue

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
        has_dist = prediction.alpha_used is not None

        if lines.player1_line is not None:
            p1_probs = prediction.prob_over_under_p1(lines.player1_line) if has_dist else None
            d1 = evaluate_individual_market(
                player_name=prediction.player1.canonical_name,
                predicted_aces=prediction.player1.predicted_aces,
                line=lines.player1_line,
                over_odds=lines.player1_over_odds,
                under_odds=lines.player1_under_odds,
                config=config,
                probs=p1_probs,
            )
            if d1 is not None:
                decisions.append(d1)
                if d1.blocked_by_blacklist:
                    blacklist_notices.append(d1.reason)

        if lines.player2_line is not None:
            p2_probs = prediction.prob_over_under_p2(lines.player2_line) if has_dist else None
            d2 = evaluate_individual_market(
                player_name=prediction.player2.canonical_name,
                predicted_aces=prediction.player2.predicted_aces,
                line=lines.player2_line,
                over_odds=lines.player2_over_odds,
                under_odds=lines.player2_under_odds,
                config=config,
                probs=p2_probs,
            )
            if d2 is not None:
                decisions.append(d2)
                if d2.blocked_by_blacklist:
                    blacklist_notices.append(d2.reason)

        if lines.global_line is not None:
            gt_probs = prediction.prob_over_under_total(lines.global_line) if has_dist else None
            dg = evaluate_global_market(
                pred_j1=prediction.player1.predicted_aces,
                pred_j2=prediction.player2.predicted_aces,
                global_line=lines.global_line,
                p1_name=prediction.player1.canonical_name,
                p2_name=prediction.player2.canonical_name,
                over_odds=lines.global_over_odds,
                under_odds=lines.global_under_odds,
                config=config,
                probs=gt_probs,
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
                    prob_p1_gt_p2=prediction.prob_p1_gt_p2,
                    prob_p2_gt_p1=prediction.prob_p2_gt_p1,
                    prob_tie=float(prediction.prob_tie or 0.0),
                )
            )

    return BettingEvaluation(
        decisions=decisions,
        blacklist_notices=blacklist_notices,
        transition_warnings=transition_warnings,
    )
