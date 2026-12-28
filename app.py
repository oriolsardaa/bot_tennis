"""Interfície web bàsica amb Streamlit per a Oracle ATP Aces Prediction (V3.0)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import src.config as config
from src.betting_rules import (
    BetDecision,
    MarketLines,
    compute_ev_pct,
    compute_ev_stake_units,
    compute_implied_prob,
    evaluate_betting_opportunities,
    is_player_blacklisted,
)
from src.config import DEFAULT_BETTING_CONFIG
from src.predict import MatchPrediction, OraclePredictor
from src.storage import BetStorage

st.set_page_config(
    page_title="Oracle V3.0 · Predicció d'Aces ATP",
    page_icon="🎾",
    layout="wide",
)


@st.cache_resource(show_spinner="Carregant model Oracle V3.0...")
def load_predictor() -> OraclePredictor:
    """Load the persisted Oracle artifact once per Streamlit server lifecycle."""
    return OraclePredictor.from_artifact(config.MODEL_ARTIFACT_PATH)


def get_storage() -> BetStorage:
    """Return BetStorage connected to the configured SQLite DB path."""
    return BetStorage(config.BETS_DB_PATH)


def _opt_float(val: float | None) -> float | None:
    if val is None or val <= 0.0:
        return None
    return float(val)


def _opt_odds(val: float | None) -> float | None:
    if val is None or val <= 1.0:
        return None
    return float(val)


def _build_comparison_rows(
    pred: MatchPrediction,
    lines: MarketLines,
) -> list[dict[str, object]]:
    """Build per-market comparison rows with calibrated probabilities, EV%, and suggested stake."""
    cfg = DEFAULT_BETTING_CONFIG
    rows: list[dict[str, object]] = []

    def add_ou_rows(
        market_label: str,
        line: float | None,
        over_odds: float | None,
        under_odds: float | None,
        probs: tuple[float, float, float],
        blacklist_player: str | None = None,
    ) -> None:
        if line is None:
            return
        p_over, p_under, p_push = probs
        over_ev = compute_ev_pct(p_over, over_odds, prob_push=p_push) if over_odds else None
        over_imp = compute_implied_prob(over_odds) if over_odds else None
        over_stake = (
            compute_ev_stake_units(p_over, over_odds, over_ev, config=cfg, prob_push=p_push)
            if (over_odds is not None and over_ev is not None)
            else 0.0
        )
        rows.append(
            {
                "Mercat": market_label,
                "Selecció": f"Over {line:.1f}",
                "Línia": line,
                "Quota": over_odds,
                "P(Over)": p_over * 100.0,
                "P(Under)": p_under * 100.0,
                "P(J1 > J2)": None,
                "P(Impl.)": over_imp * 100.0 if over_imp is not None else None,
                "+EV%": over_ev * 100.0 if over_ev is not None else None,
                "Stake (U)": over_stake,
                "Estat": (
                    "VALOR"
                    if (over_ev is not None and over_ev >= cfg.min_ev_pct)
                    else ("Sense valor" if over_odds else "Sense quota")
                ),
            }
        )

        under_ev = compute_ev_pct(p_under, under_odds, prob_push=p_push) if under_odds else None
        under_imp = compute_implied_prob(under_odds) if under_odds else None
        blocked = bool(blacklist_player and is_player_blacklisted(blacklist_player, cfg.under_blacklist))
        under_stake = (
            0.0
            if blocked
            else (
                compute_ev_stake_units(p_under, under_odds, under_ev, config=cfg, prob_push=p_push)
                if (under_odds is not None and under_ev is not None)
                else 0.0
            )
        )
        if blocked:
            status = "LLISTA NEGRA"
        elif under_ev is not None and under_ev >= cfg.min_ev_pct:
            status = "VALOR"
        elif under_odds:
            status = "Sense valor"
        else:
            status = "Sense quota"
        rows.append(
            {
                "Mercat": market_label,
                "Selecció": f"Under {line:.1f}",
                "Línia": line,
                "Quota": under_odds,
                "P(Over)": p_over * 100.0,
                "P(Under)": p_under * 100.0,
                "P(J1 > J2)": None,
                "P(Impl.)": under_imp * 100.0 if under_imp is not None else None,
                "+EV%": under_ev * 100.0 if under_ev is not None else None,
                "Stake (U)": under_stake,
                "Estat": status,
            }
        )

    add_ou_rows(
        "Total Partit",
        lines.global_line,
        lines.global_over_odds,
        lines.global_under_odds,
        pred.prob_over_under_total(lines.global_line) if lines.global_line is not None else (0.0, 0.0, 0.0),
    )
    add_ou_rows(
        f"J1 · {pred.player1.canonical_name}",
        lines.player1_line,
        lines.player1_over_odds,
        lines.player1_under_odds,
        pred.prob_over_under_p1(lines.player1_line) if lines.player1_line is not None else (0.0, 0.0, 0.0),
        blacklist_player=pred.player1.canonical_name,
    )
    add_ou_rows(
        f"J2 · {pred.player2.canonical_name}",
        lines.player2_line,
        lines.player2_over_odds,
        lines.player2_under_odds,
        pred.prob_over_under_p2(lines.player2_line) if lines.player2_line is not None else (0.0, 0.0, 0.0),
        blacklist_player=pred.player2.canonical_name,
    )

    p1_win = float(pred.prob_p1_gt_p2 or 0.0)
    p2_win = float(pred.prob_p2_gt_p1 or 0.0)
    p_tie = float(pred.prob_tie or 0.0)
    for label, p_side, odds in (
        (f"H2H · {pred.player1.canonical_name}", p1_win, lines.h2h_p1_odds),
        (f"H2H · {pred.player2.canonical_name}", p2_win, lines.h2h_p2_odds),
    ):
        ev = compute_ev_pct(p_side, odds, prob_push=p_tie) if odds else None
        imp = compute_implied_prob(odds) if odds else None
        stake = (
            compute_ev_stake_units(p_side, odds, ev, config=cfg, prob_push=p_tie)
            if (odds is not None and ev is not None)
            else 0.0
        )
        rows.append(
            {
                "Mercat": "H2H (més aces)",
                "Selecció": label,
                "Línia": None,
                "Quota": odds,
                "P(Over)": None,
                "P(Under)": None,
                "P(J1 > J2)": p1_win * 100.0 if label.endswith(pred.player1.canonical_name) else p2_win * 100.0,
                "P(Impl.)": imp * 100.0 if imp is not None else None,
                "+EV%": ev * 100.0 if ev is not None else None,
                "Stake (U)": stake,
                "Estat": (
                    "VALOR"
                    if (ev is not None and ev >= cfg.min_ev_pct)
                    else ("Sense valor" if odds else "Sense quota")
                ),
            }
        )

    return rows


def _fmt_pct(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{float(val):.1f}%"


def _fmt_ev(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{float(val):+.1f}%"


def _distribution_chart_df(samples: np.ndarray, label: str) -> pd.DataFrame:
    arr = np.asarray(samples, dtype=int)
    if arr.size == 0:
        return pd.DataFrame()
    lo = int(np.percentile(arr, 1))
    hi = int(np.percentile(arr, 99))
    trimmed = arr[(arr >= lo) & (arr <= hi)]
    values, counts = np.unique(trimmed, return_counts=True)
    probs = counts / arr.size * 100.0
    return pd.DataFrame({label: probs}, index=pd.Index(values, name="Aces"))


def _render_analyze_tab(predictor: OraclePredictor, storage: BetStorage) -> None:
    st.subheader("Configuració del partit")
    players = sorted(predictor.players)
    if len(players) < 2:
        st.error("El model carregat no té prou jugadors disponibles.")
        return

    default_p1 = players.index("Jannik Sinner") if "Jannik Sinner" in players else 0
    default_p2 = players.index("Carlos Alcaraz") if "Carlos Alcaraz" in players else min(1, len(players) - 1)

    c1, c2 = st.columns(2)
    with c1:
        p1 = st.selectbox("Jugador 1 (J1)", players, index=default_p1, key="p1_select")
    with c2:
        p2 = st.selectbox("Jugador 2 (J2)", players, index=default_p2, key="p2_select")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        surface = st.selectbox("Superfície", ["Hard", "Clay", "Grass"], index=0)
    with m2:
        indoor_label = st.selectbox("Condició", ["Outdoor", "Indoor"], index=0)
        indoor_int = 1 if indoor_label == "Indoor" else 0
    with m3:
        best_of_label = st.selectbox("Format", ["BO3", "BO5"], index=0)
        best_of = 3 if best_of_label == "BO3" else 5
    with m4:
        default_games = 22.5 if best_of == 3 else 36.5
        total_games = st.number_input(
            "TotalJocs esperat",
            min_value=12.0,
            max_value=70.0,
            value=default_games,
            step=0.5,
        )

    with st.expander("Línies i quotes Winamax (4 mercats)", expanded=True):
        st.caption(
            "Deixa en blanc o a 0 qualsevol línia/quota que no tinguis. "
            "H2H s'avalua en 2-way (J1 vs J2) mostrant també la probabilitat d'empat."
        )
        t_col, j1_col, j2_col, h2h_col = st.columns(4)
        with t_col:
            st.markdown("**Total Partit**")
            lt = _opt_float(st.number_input("Línia Total", min_value=0.0, max_value=80.0, value=0.0, step=0.5, key="lt"))
            ot = _opt_odds(st.number_input("Quota Over Total", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="ot"))
            ut = _opt_odds(st.number_input("Quota Under Total", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="ut"))
        with j1_col:
            st.markdown(f"**J1 · {p1}**")
            l1 = _opt_float(st.number_input("Línia J1", min_value=0.0, max_value=60.0, value=0.0, step=0.5, key="l1"))
            o1 = _opt_odds(st.number_input("Quota Over J1", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="o1"))
            u1 = _opt_odds(st.number_input("Quota Under J1", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="u1"))
        with j2_col:
            st.markdown(f"**J2 · {p2}**")
            l2 = _opt_float(st.number_input("Línia J2", min_value=0.0, max_value=60.0, value=0.0, step=0.5, key="l2"))
            o2 = _opt_odds(st.number_input("Quota Over J2", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="o2"))
            u2 = _opt_odds(st.number_input("Quota Under J2", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="u2"))
        with h2h_col:
            st.markdown("**H2H (més aces, 2-way)**")
            h1 = _opt_odds(st.number_input("Quota H2H J1", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="h1"))
            h2 = _opt_odds(st.number_input("Quota H2H J2", min_value=0.0, max_value=30.0, value=0.0, step=0.05, key="h2"))

    if p1 == p2:
        st.warning("Selecciona dos jugadors diferents per calcular la predicció.")
        return

    lines = MarketLines(
        player1_line=l1,
        player1_over_odds=o1,
        player1_under_odds=u1,
        player2_line=l2,
        player2_over_odds=o2,
        player2_under_odds=u2,
        global_line=lt,
        global_over_odds=ot,
        global_under_odds=ut,
        h2h_p1_odds=h1,
        h2h_p2_odds=h2,
    )

    pred = predictor.predict_match(
        player1=p1,
        player2=p2,
        surface=surface,
        indoor=indoor_int,
        best_of=best_of,
        total_games=total_games,
    )
    evaluation = evaluate_betting_opportunities(pred, lines=lines, config=DEFAULT_BETTING_CONFIG)

    st.divider()
    st.subheader("Projecció d'aces (P25–P75)")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Partit",
        f"{pred.total_predicted_aces:.1f} aces",
        help=f"Interval P25–P75: {pred.total_p25:.1f}–{pred.total_p75:.1f}",
    )
    k1.caption(f"P25–P75: **{pred.total_p25:.0f} – {pred.total_p75:.0f}** (P10–P90: {pred.total_p10:.0f}–{pred.total_p90:.0f})")

    k2.metric(
        pred.player1.canonical_name,
        f"{pred.player1.predicted_aces:.1f} aces",
        help=f"Ritme: {pred.player1.predicted_ace_rate*100:.1f}%",
    )
    k2.caption(f"P25–P75: **{pred.player1.p25:.0f} – {pred.player1.p75:.0f}** · {pred.player1.predicted_ace_rate*100:.1f}% svpt")

    k3.metric(
        pred.player2.canonical_name,
        f"{pred.player2.predicted_aces:.1f} aces",
        help=f"Ritme: {pred.player2.predicted_ace_rate*100:.1f}%",
    )
    k3.caption(f"P25–P75: **{pred.player2.p25:.0f} – {pred.player2.p75:.0f}** · {pred.player2.predicted_ace_rate*100:.1f}% svpt")

    k4.metric(
        f"P({pred.player1.canonical_name} > {pred.player2.canonical_name})",
        f"{(pred.prob_p1_gt_p2 or 0.0)*100:.1f}%",
    )
    k4.caption(
        f"P(J2 > J1): **{(pred.prob_p2_gt_p1 or 0.0)*100:.1f}%** · "
        f"Empat: **{(pred.prob_tie or 0.0)*100:.1f}%**"
    )

    # Avisos clars: transició de gira (>14 dies), llista negra de canoners, fallback causal
    blacklisted = [
        name
        for name in (pred.player1.canonical_name, pred.player2.canonical_name)
        if is_player_blacklisted(name, DEFAULT_BETTING_CONFIG.under_blacklist)
    ]
    for msg in evaluation.transition_warnings:
        st.warning(msg)
    if blacklisted:
        st.error(
            "🚫 Llista negra de canoners (alta variància): "
            + ", ".join(blacklisted)
            + ". Els mercats **Under individual** queden bloquejats."
        )
    for msg in evaluation.blacklist_notices:
        st.error(f"🚫 {msg}")
    for msg in pred.warnings:
        st.info(f"ℹ️ {msg}")

    # Taula comparativa
    st.subheader("Comparativa de valor (+EV%) i probabilitats")
    bet_decisions = [d for d in evaluation.decisions if d.action == "BET"]
    best_decision: BetDecision | None = (
        max(
            bet_decisions,
            key=lambda d: (d.ev_pct if d.ev_pct is not None else -1.0, d.margin),
        )
        if bet_decisions
        else None
    )

    if best_decision is not None:
        ev_txt = f" | EV **{best_decision.ev_pct*100:+.1f}%**" if best_decision.ev_pct is not None else ""
        odds_txt = f" @ **{best_decision.odds:.2f}**" if best_decision.odds is not None else ""
        st.success(
            f"⭐ Millor valor: **{best_decision.selection}**{odds_txt}{ev_txt} · "
            f"Stake suggerit: **{best_decision.stake_units:.1f}U** — {best_decision.reason}"
        )

    rows = _build_comparison_rows(pred, lines)
    df_comp = pd.DataFrame(rows)
    if not df_comp.empty:
        best_ev_idx = None
        ev_vals = df_comp["+EV%"].dropna()
        if not ev_vals.empty:
            cand_idx = int(ev_vals.idxmax())
            if float(df_comp.loc[cand_idx, "+EV%"]) >= DEFAULT_BETTING_CONFIG.min_ev_pct * 100.0:
                if df_comp.loc[cand_idx, "Estat"] == "VALOR":
                    best_ev_idx = cand_idx

        def _highlight_best(row: pd.Series) -> list[str]:
            if best_ev_idx is not None and row.name == best_ev_idx:
                return ["background-color: #1e4620; color: #ffffff; font-weight: bold"] * len(row)
            if row["Estat"] == "LLISTA NEGRA":
                return ["background-color: #5c1d1d; color: #ffffff"] * len(row)
            return [""] * len(row)

        display_df = df_comp.copy()
        display_df["Línia"] = display_df["Línia"].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
        display_df["Quota"] = display_df["Quota"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "—")
        display_df["P(Over)"] = display_df["P(Over)"].map(_fmt_pct)
        display_df["P(Under)"] = display_df["P(Under)"].map(_fmt_pct)
        display_df["P(J1 > J2)"] = display_df["P(J1 > J2)"].map(_fmt_pct)
        display_df["P(Impl.)"] = display_df["P(Impl.)"].map(_fmt_pct)
        display_df["+EV%"] = display_df["+EV%"].map(_fmt_ev)
        display_df["Stake (U)"] = display_df["Stake (U)"].map(lambda x: f"{float(x):.1f}" if float(x) > 0 else "—")

        st.dataframe(
            display_df.style.apply(_highlight_best, axis=1),
            width="stretch",
            hide_index=True,
        )

    # Gràfic de distribució d'aces
    st.subheader("Distribució estimada d'aces")
    chart_choice = st.radio(
        "Mostra distribució de:",
        ["Total Partit", f"J1 · {pred.player1.canonical_name}", f"J2 · {pred.player2.canonical_name}"],
        horizontal=True,
    )
    if chart_choice == "Total Partit" and pred.total_samples is not None:
        st.bar_chart(_distribution_chart_df(pred.total_samples, "Probabilitat (%)"))
    elif chart_choice.startswith("J1") and pred.player1.samples is not None:
        st.bar_chart(_distribution_chart_df(pred.player1.samples, "Probabilitat (%)"))
    elif chart_choice.startswith("J2") and pred.player2.samples is not None:
        st.bar_chart(_distribution_chart_df(pred.player2.samples, "Probabilitat (%)"))
    else:
        st.caption("No hi ha mostres simulades disponibles per a aquest artefacte.")

    # Registrar aposta a data/bets.db
    st.divider()
    st.subheader("Registrar aposta a la base de dades")
    default_market = "OVER_GLOBAL"
    default_line = float(lt or 0.0)
    default_odds = float(ot or 1.90)
    default_stake = 1.0
    default_notes = ""

    if best_decision is not None:
        if best_decision.side == "OVER":
            default_market = "OVER_GLOBAL" if "Global" in best_decision.market else "OVER_IND"
        elif best_decision.side == "UNDER":
            default_market = "UNDER_GLOBAL" if "Global" in best_decision.market else "UNDER_IND"
        elif best_decision.side == "H2H":
            default_market = "H2H"
        if best_decision.odds is not None and best_decision.odds > 1.0:
            default_odds = float(best_decision.odds)
        if best_decision.stake_units > 0:
            default_stake = float(best_decision.stake_units)
        default_notes = best_decision.selection
        if "Global" in best_decision.market and lt is not None:
            default_line = float(lt)
        elif pred.player1.canonical_name in best_decision.selection and l1 is not None:
            default_line = float(l1)
        elif pred.player2.canonical_name in best_decision.selection and l2 is not None:
            default_line = float(l2)

    market_options = ["OVER_GLOBAL", "UNDER_GLOBAL", "OVER_IND", "UNDER_IND", "H2H"]
    with st.form("log_bet_form", clear_on_submit=False):
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            log_market = st.selectbox(
                "Mercat",
                market_options,
                index=market_options.index(default_market) if default_market in market_options else 0,
            )
        with fc2:
            log_line = st.number_input("Línia (0 si H2H)", min_value=0.0, max_value=80.0, value=default_line, step=0.5)
        with fc3:
            log_odds = st.number_input("Quota Winamax", min_value=1.01, max_value=50.0, value=max(1.01, default_odds), step=0.01)
        with fc4:
            log_stake = st.number_input("Stake (unitats)", min_value=0.1, max_value=20.0, value=max(0.1, default_stake), step=0.1)

        log_notes = st.text_input("Notes / selecció", value=default_notes)
        submitted = st.form_submit_button("💾 Registrar aposta", type="primary")

    if submitted:
        try:
            saved = storage.log_bet(
                match_name=f"{pred.player1.canonical_name} vs {pred.player2.canonical_name}",
                market=log_market,
                line=None if (log_market == "H2H" and log_line == 0.0) else float(log_line),
                odds=float(log_odds),
                stake=float(log_stake),
                status="PENDING",
                surface_type=pred.surface_type,
                notes=log_notes.strip() or None,
            )
            st.success(
                f"✅ Aposta registrada (#{saved['id']}): **{saved['match_name']}** · "
                f"{saved['market']} @ {saved['odds']:.2f} · {saved['stake']:.1f}U (PENDING)"
            )
        except ValueError as exc:
            st.error(f"No s'ha pogut registrar l'aposta: {exc}")


def _render_history_tab(storage: BetStorage) -> None:
    stats = storage.get_stats()
    overall = stats["overall"]
    by_market = stats["by_market"]

    st.subheader("KPIs de rendiment")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Yield / ROI", f"{overall.yield_pct:+.1f}%")
    k2.metric("Encert", f"{overall.win_rate_pct:.1f}%", f"{overall.wins}W - {overall.losses}L")
    k3.metric("Benefici net", f"{overall.net_profit:+.2f} U", f"{overall.total_staked:.1f} U jugats")
    k4.metric("Pendents / Totals", f"{overall.pending_bets}", f"{overall.total_bets} registrades")

    st.markdown("**Desglossament per mercat**")
    breakdown_rows = []
    for mg in ("OVER", "UNDER", "H2H"):
        ms = by_market[mg]
        breakdown_rows.append(
            {
                "Mercat": mg,
                "Totals": ms.total_bets,
                "Liquid.": ms.settled_bets,
                "W-L": f"{ms.wins}-{ms.losses}",
                "Encert": f"{ms.win_rate_pct:.1f}%",
                "Apostat (U)": f"{ms.total_staked:.1f}",
                "Benefici (U)": f"{ms.net_profit:+.2f}",
                "Yield": f"{ms.yield_pct:+.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(breakdown_rows), width="stretch", hide_index=True)

    all_bets = storage.list_bets(limit=1000)
    if not all_bets:
        st.info("Encara no hi ha apostes registrades a la base de dades.")
        return

    df_all = pd.DataFrame(all_bets)
    df_settled = df_all[df_all["status"].isin(["WON", "LOST"])].sort_values("id")
    st.subheader("Benefici acumulat (U)")
    if not df_settled.empty:
        df_settled = df_settled.copy()
        df_settled["Benefici acumulat (U)"] = df_settled["profit_units"].astype(float).cumsum()
        df_settled["#"] = range(1, len(df_settled) + 1)
        st.line_chart(df_settled.set_index("#")[["Benefici acumulat (U)"]])
    else:
        st.caption("Marca alguna aposta com a WON o LOST per veure l'evolució acumulada.")

    # Apostes pendents amb accions ràpides
    pending = [b for b in all_bets if b["status"] == "PENDING"]
    st.subheader(f"Apostes pendents ({len(pending)})")
    if pending:
        for bet in pending:
            b_col, w_col, l_col, v_col = st.columns([5, 1, 1, 1])
            line_txt = f" {bet['line']:.1f}" if bet.get("line") is not None else ""
            with b_col:
                st.markdown(
                    f"**#{bet['id']}** · {bet['match_name']} · `{bet['market']}{line_txt}` "
                    f"@ **{bet['odds']:.2f}** · **{bet['stake']:.1f}U**"
                )
            with w_col:
                if st.button("WON", key=f"won_{bet['id']}"):
                    storage.update_bet_result(int(bet["id"]), "WON")
                    st.rerun()
            with l_col:
                if st.button("LOST", key=f"lost_{bet['id']}"):
                    storage.update_bet_result(int(bet["id"]), "LOST")
                    st.rerun()
            with v_col:
                if st.button("VOID", key=f"void_{bet['id']}"):
                    storage.update_bet_result(int(bet["id"]), "VOID")
                    st.rerun()
    else:
        st.caption("No tens cap aposta pendent ara mateix.")

    # Historial filtrable
    st.subheader("Historial filtrable")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        status_filter = st.multiselect(
            "Estat",
            ["PENDING", "WON", "LOST", "VOID"],
            default=["PENDING", "WON", "LOST", "VOID"],
        )
    with fc2:
        group_filter = st.multiselect(
            "Grup mercat",
            ["OVER", "UNDER", "H2H"],
            default=["OVER", "UNDER", "H2H"],
        )
    with fc3:
        search_txt = st.text_input("Cerca partit o notes", "").strip().lower()

    df_filt = df_all[
        df_all["status"].isin(status_filter) & df_all["market_group"].isin(group_filter)
    ].copy()
    if search_txt:
        mask = df_filt["match_name"].fillna("").str.lower().str.contains(search_txt, regex=False) | (
            df_filt["notes"].fillna("").str.lower().str.contains(search_txt, regex=False)
        )
        df_filt = df_filt[mask]

    cols_show = [
        "id",
        "created_at",
        "match_name",
        "market",
        "line",
        "odds",
        "stake",
        "status",
        "profit_units",
        "surface_type",
        "notes",
    ]
    st.dataframe(df_filt[cols_show], width="stretch", hide_index=True)


def main() -> None:
    st.title("🎾 Oracle V3.0 · Predicció d'Aces ATP")
    predictor = load_predictor()
    storage = get_storage()

    st.caption(
        f"Model: `{predictor.model_version}` · Dades fins a: `{predictor.state.get('dataset_max_date', '—')}` · "
        f"Jugadors carregats: `{len(predictor.players)}`"
    )

    tab_analyze, tab_history = st.tabs(["Analitzar partit", "Historial i Stats"])
    with tab_analyze:
        _render_analyze_tab(predictor, storage)
    with tab_history:
        _render_history_tab(storage)


if __name__ == "__main__":
    main()
