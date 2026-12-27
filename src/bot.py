"""Hardened Telegram bot for Oracle ATP Aces Prediction (HTML parse_mode, logging, fuzzy matching)."""

from __future__ import annotations

import html
import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import telebot

from src.betting_rules import BettingEvaluation, MarketLines, evaluate_betting_opportunities
from src.config import (
    BOT_LOG_PATH,
    DEFAULT_BETTING_CONFIG,
    MODEL_ARTIFACT_PATH,
    get_allowed_chat_ids,
    get_telegram_token,
)
from src.predict import InvalidSurfaceError, MatchPrediction, OraclePredictor, PlayerNotFoundError

logger = logging.getLogger(__name__)
_COMMAND_PREFIX_RE = re.compile(r"^/\w+(?:@\w+)?\s*", re.IGNORECASE)


def configure_logging(log_path: Path | str = BOT_LOG_PATH) -> None:
    """Configure structured file + stream logging without leaking sensitive tokens."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    file_handler = RotatingFileHandler(
        path, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)


def escape_html(value: object) -> str:
    """Escape text safely for Telegram HTML parse_mode."""
    return html.escape(str(value), quote=False)


def parse_aces_command(text: str) -> tuple[dict[str, Any], MarketLines | None]:
    """Parse `/aces` or `/analitza` arguments.

    Core 6 parameters:
      Jugador1, Jugador2, Superficie, Indoor(0/1), BO(3/5), TotalJocs

    Optional extras (positional 7..11 or key=value pairs):
      l1=<float> (line P1), l2=<float> (line P2), lt=<float> (global line),
      h1=<float> (H2H odds P1), h2=<float> (H2H odds P2),
      o1/u1, o2/u2, ot/ut (optional over/under odds)
    """
    payload = _COMMAND_PREFIX_RE.sub("", text.strip(), count=1).strip()
    if not payload:
        raise ValueError(
            "Falten paràmetres. Format: /aces Jugador1, Jugador2, Superfície, Indoor(0/1), BO(3/5), TotalJocs"
        )

    raw_parts = [part.strip() for part in payload.split(",")]
    if len(raw_parts) < 6:
        raise ValueError(
            f"Calen com a mínim 6 paràmetres separats per comes (rebuts {len(raw_parts)})."
        )

    player1, player2, surface = raw_parts[0], raw_parts[1], raw_parts[2]
    try:
        indoor = int(raw_parts[3])
        best_of = int(raw_parts[4])
        total_games = float(raw_parts[5])
    except ValueError as exc:
        raise ValueError(
            "Indoor, BO i TotalJocs han de ser numèrics (ex: Hard, 0, 3, 22.5)."
        ) from exc

    core = {
        "player1": player1,
        "player2": player2,
        "surface": surface,
        "indoor": indoor,
        "best_of": best_of,
        "total_games": total_games,
    }

    extras = [p for p in raw_parts[6:] if p != ""]
    if not extras:
        return core, None

    line_kwargs: dict[str, float | None] = {
        "player1_line": None,
        "player1_over_odds": None,
        "player1_under_odds": None,
        "player2_line": None,
        "player2_over_odds": None,
        "player2_under_odds": None,
        "global_line": None,
        "global_over_odds": None,
        "global_under_odds": None,
        "h2h_p1_odds": None,
        "h2h_p2_odds": None,
    }
    key_aliases = {
        "l1": "player1_line",
        "o1": "player1_over_odds",
        "u1": "player1_under_odds",
        "l2": "player2_line",
        "o2": "player2_over_odds",
        "u2": "player2_under_odds",
        "lt": "global_line",
        "lg": "global_line",
        "ot": "global_over_odds",
        "ut": "global_under_odds",
        "h1": "h2h_p1_odds",
        "h2": "h2h_p2_odds",
    }
    positional_keys = [
        "player1_line",
        "player2_line",
        "global_line",
        "h2h_p1_odds",
        "h2h_p2_odds",
    ]

    pos_idx = 0
    for token in extras:
        if "=" in token:
            k_raw, v_raw = token.split("=", 1)
            key = key_aliases.get(k_raw.strip().lower())
            if key is None:
                raise ValueError(
                    f"Paràmetre opcional desconegut '{k_raw.strip()}'. "
                    "Claus vàlides: l1, l2, lt, h1, h2, o1, u1, o2, u2, ot, ut."
                )
            try:
                line_kwargs[key] = float(v_raw.strip())
            except ValueError as exc:
                raise ValueError(f"Valor no numèric per a {k_raw.strip()}: '{v_raw.strip()}'.") from exc
        else:
            if pos_idx >= len(positional_keys):
                raise ValueError("Massa paràmetres opcionals posicionals.")
            try:
                line_kwargs[positional_keys[pos_idx]] = float(token)
            except ValueError as exc:
                raise ValueError(f"Paràmetre opcional no numèric: '{token}'.") from exc
            pos_idx += 1

    return core, MarketLines(**line_kwargs)


def format_prediction_html(
    prediction: MatchPrediction,
    evaluation: BettingEvaluation,
) -> str:
    """Format match prediction and betting rules cleanly in Telegram HTML."""
    p1 = prediction.player1
    p2 = prediction.player2
    cond_label = "Indoor 🏟️" if prediction.indoor == 1 else "Outdoor ☀️"

    def _fmt_interval(side) -> str:
        if side.p25 is not None and side.p75 is not None:
            return f" | P25–P75: {side.p25:.0f}–{side.p75:.0f}"
        return ""

    tot_interval = ""
    if prediction.total_p25 is not None and prediction.total_p75 is not None:
        tot_interval = f" (P25–P75: {prediction.total_p25:.0f}–{prediction.total_p75:.0f})"

    lines: list[str] = [
        "🎾 <b>ORACLE V3.0 (XGB + NegBin)</b>",
        (
            f"👤 <b>{escape_html(p1.canonical_name)}</b> ({p1.height_cm:.0f}cm, {escape_html(p1.hand)}) "
            f"vs <b>{escape_html(p2.canonical_name)}</b> ({p2.height_cm:.0f}cm, {escape_html(p2.hand)})"
        ),
        (
            f"🌍 {escape_html(prediction.surface_type)} | {cond_label} | ⚙️ BO{prediction.best_of}"
        ),
        f"📊 Línia Mercat: <b>{prediction.total_games:.1f} Jocs</b> (dades fins {escape_html(prediction.dataset_max_date)})",
        "━━━━━━━━━━━━━━━━━━",
        (
            f"👉 {escape_html(p1.canonical_name)}: <b>{p1.predicted_aces:.1f} Aces</b>"
            f"{_fmt_interval(p1)} "
            f"({p1.predicted_ace_rate * 100:.1f}% | mostra {escape_html(prediction.surface_type)}: {p1.surface_type_matches})"
        ),
        (
            f"👉 {escape_html(p2.canonical_name)}: <b>{p2.predicted_aces:.1f} Aces</b>"
            f"{_fmt_interval(p2)} "
            f"({p2.predicted_ace_rate * 100:.1f}% | mostra {escape_html(prediction.surface_type)}: {p2.surface_type_matches})"
        ),
        f"➕ Total projectat: <b>{prediction.total_predicted_aces:.1f} Aces</b>{tot_interval}",
    ]
    if prediction.prob_p1_gt_p2 is not None and prediction.prob_p2_gt_p1 is not None:
        tie_pct = float(prediction.prob_tie or 0.0) * 100.0
        lines.append(
            f"⚔️ H2H Aces: <b>{escape_html(p1.canonical_name)}</b> {prediction.prob_p1_gt_p2*100:.1f}% | "
            f"Empat {tie_pct:.1f}% | "
            f"<b>{escape_html(p2.canonical_name)}</b> {prediction.prob_p2_gt_p1*100:.1f}%"
        )

    if prediction.warnings:
        lines.append("")
        lines.append("ℹ️ <b>Avisos de dades:</b>")
        for warn in prediction.warnings:
            lines.append(f"• {escape_html(warn)}")

    if evaluation.transition_warnings:
        lines.append("")
        lines.append("🧭 <b>Avisos de transició de gira:</b>")
        for tw in evaluation.transition_warnings:
            lines.append(f"• {escape_html(tw)}")

    if evaluation.decisions:
        lines.append("")
        lines.append("💰 <b>Regles d'apostes:</b>")
        for dec in evaluation.decisions:
            if dec.action == "AVOID":
                lines.append(f"• 🚫 {escape_html(dec.reason)}")
            else:
                odds_txt = f" @ {dec.odds:.2f}" if dec.odds is not None else ""
                lines.append(
                    f"• ✅ <b>{escape_html(dec.selection)}</b>{odds_txt} — "
                    f"Stake <b>{dec.stake_units:.1f}U</b> ({escape_html(dec.reason)})"
                )

    return "\n".join(lines)


def format_error_html(
    title: str,
    detail: str,
    suggestions: list[str] | None = None,
) -> str:
    """Format an informative, HTML-escaped error message for Telegram."""
    parts = [f"⚠️ <b>{escape_html(title)}</b>", escape_html(detail)]
    if suggestions:
        escaped_sugs = ", ".join(f"<code>{escape_html(s)}</code>" for s in suggestions)
        parts.append(f"💡 Suggeriments: {escaped_sugs}")
    return "\n".join(parts)


def create_bot(
    token: str | None = None,
    allowed_chat_ids: tuple[int, ...] | None = None,
    predictor: OraclePredictor | None = None,
) -> telebot.TeleBot:
    """Create and configure the TeleBot instance with handlers and access control."""
    bot_token = get_telegram_token() if token is None else token
    if not bot_token:
        raise RuntimeError(
            "Falta TELEGRAM_BOT_TOKEN a l'entorn (.env). Configura'l abans d'arrencar el bot."
        )

    auth_chats = get_allowed_chat_ids() if allowed_chat_ids is None else allowed_chat_ids
    oracle = predictor or OraclePredictor.from_artifact(MODEL_ARTIFACT_PATH)
    bot = telebot.TeleBot(bot_token, parse_mode="HTML")

    def _is_authorized(message: Any) -> bool:
        if not auth_chats:
            return True
        chat_id = getattr(getattr(message, "chat", None), "id", None)
        return chat_id in auth_chats

    @bot.message_handler(commands=["start", "help"])
    def handle_help(message: Any) -> None:
        if not _is_authorized(message):
            logger.warning("Unauthorized /help access attempt from chat_id=%s", message.chat.id)
            return

        help_text = (
            "Hola! Soc l'<b>Oracle ATP Aces V3.0</b> 🤖🎾\n\n"
            "<b>Ús bàsic (6 paràmetres):</b>\n"
            "<code>/aces Jugador 1, Jugador 2, Superfície, Indoor(0/1), Sets(3/5), TotalJocs</code>\n\n"
            "<b>Ús ampliat amb línies/quotes Winamax (opcional):</b>\n"
            "<code>/aces Jannik Sinner, Carlos Alcaraz, Hard, 1, 3, 22.5, l1=8.5, l2=5.5, lt=14.5, h1=1.90, h2=1.90</code>\n"
            "<i>(o amb la comanda equivalent /analitza)</i>\n\n"
            "📌 <b>Exemple Outdoor:</b>\n"
            "<code>/aces Jannik Sinner, Carlos Alcaraz, Hard, 0, 3, 22.5</code>\n\n"
            "📌 <b>Exemple Indoor:</b>\n"
            "<code>/aces Alexander Zverev, Ugo Humbert, Hard, 1, 3, 20.5</code>"
        )
        bot.reply_to(message, help_text, parse_mode="HTML")

    @bot.message_handler(commands=["aces", "analitza"])
    def handle_aces(message: Any) -> None:
        if not _is_authorized(message):
            logger.warning("Unauthorized /aces access attempt from chat_id=%s", message.chat.id)
            bot.reply_to(
                message,
                format_error_html("Accés denegat", "Aquest xat no està autoritzat."),
                parse_mode="HTML",
            )
            return

        try:
            core, lines = parse_aces_command(message.text or "")
            prediction = oracle.predict_match(**core)
            evaluation = evaluate_betting_opportunities(
                prediction=prediction,
                lines=lines,
                config=DEFAULT_BETTING_CONFIG,
            )
            response = format_prediction_html(prediction, evaluation)
            bot.reply_to(message, response, parse_mode="HTML")
        except PlayerNotFoundError as exc:
            logger.info("Player lookup failed: %s", exc)
            bot.reply_to(
                message,
                format_error_html(
                    "Jugador no trobat o ambigu",
                    str(exc),
                    suggestions=exc.suggestions,
                ),
                parse_mode="HTML",
            )
        except (InvalidSurfaceError, ValueError) as exc:
            logger.info("Invalid command input: %s", exc)
            bot.reply_to(
                message,
                format_error_html("Paràmetres invàlids", str(exc)),
                parse_mode="HTML",
            )
        except Exception as exc:
            logger.exception("Unexpected error handling command: %s", message.text)
            bot.reply_to(
                message,
                format_error_html(
                    "Error en processar la comanda",
                    f"{type(exc).__name__}: {exc}",
                ),
                parse_mode="HTML",
            )

    return bot


def main() -> None:
    configure_logging()
    logger.info("Starting Oracle ATP Aces Telegram bot...")
    bot = create_bot()
    logger.info("Bot ready. Starting infinity_polling...")
    bot.infinity_polling(skip_pending=True)


if __name__ == "__main__":
    main()
