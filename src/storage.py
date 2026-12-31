"""SQLite persistence layer for tracking placed bets and performance stats (/log, /stats)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import BASE_DIR

DEFAULT_BETS_DB_PATH: Path = BASE_DIR / "data" / "bets.db"

VALID_MARKET_GROUPS = {"OVER", "UNDER", "H2H"}
VALID_STATUSES = {"PENDING", "WON", "LOST", "VOID"}


def normalize_market_group(market: str) -> tuple[str, str]:
    """Normalize user market string into (canonical_market, market_group in OVER/UNDER/H2H)."""
    cleaned = str(market).strip().upper().replace(" ", "_")
    if not cleaned:
        raise ValueError("El mercat no pot estar buit (usa ex. OVER, UNDER, H2H).")

    if cleaned in {"OVER", "OVER_IND", "OVER_INDIVIDUAL", "OVER_GLOBAL", "+"} or "OVER" in cleaned:
        return cleaned, "OVER"
    if cleaned in {"UNDER", "UNDER_IND", "UNDER_INDIVIDUAL", "UNDER_GLOBAL", "-"} or "UNDER" in cleaned:
        return cleaned, "UNDER"
    if cleaned in {"H2H", "ML", "MES_ACES", "MOST_ACES"} or "H2H" in cleaned:
        return cleaned, "H2H"
    raise ValueError(
        f"Mercat '{market}' no reconegut. Usa OVER, UNDER o H2H (ex: OVER, UNDER_IND, H2H)."
    )


def normalize_bet_status(status: str) -> str:
    """Normalize bet outcome status to PENDING, WON, LOST, or VOID."""
    cleaned = str(status).strip().upper()
    aliases = {
        "W": "WON",
        "WIN": "WON",
        "WON": "WON",
        "GANADA": "WON",
        "GUANYADA": "WON",
        "L": "LOST",
        "LOSS": "LOST",
        "LOST": "LOST",
        "PERDIDA": "LOST",
        "PERDUDA": "LOST",
        "V": "VOID",
        "VOID": "VOID",
        "PUSH": "VOID",
        "REEMBOLSADA": "VOID",
        "NULA": "VOID",
        "P": "PENDING",
        "PENDING": "PENDING",
        "PENDENT": "PENDING",
        "PENDIENTE": "PENDING",
    }
    norm = aliases.get(cleaned)
    if norm is None or norm not in VALID_STATUSES:
        raise ValueError(
            f"Estat '{status}' no vàlid. Valors permesos: WON/GANADA, LOST/PERDUDA, VOID, PENDING."
        )
    return norm


def compute_profit_units(status: str, odds: float, stake: float) -> float:
    """Compute realized profit in stake units for a bet status."""
    if status == "WON":
        return float(stake) * (float(odds) - 1.0)
    if status == "LOST":
        return -float(stake)
    return 0.0


@dataclass(frozen=True)
class MarketSummary:
    """Aggregated betting performance summary."""

    total_bets: int
    settled_bets: int
    pending_bets: int
    void_bets: int
    wins: int
    losses: int
    win_rate_pct: float
    total_staked: float
    net_profit: float
    yield_pct: float


class BetStorage:
    """SQLite-backed storage for ATP ace bets."""

    def __init__(self, db_path: Path | str = DEFAULT_BETS_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    match_name TEXT NOT NULL,
                    market TEXT NOT NULL,
                    market_group TEXT NOT NULL,
                    line REAL,
                    odds REAL NOT NULL,
                    stake REAL NOT NULL,
                    status TEXT NOT NULL,
                    profit_units REAL NOT NULL,
                    surface_type TEXT,
                    notes TEXT
                )
                """
            )
            conn.commit()

    def log_bet(
        self,
        match_name: str,
        market: str,
        line: float | None,
        odds: float,
        stake: float,
        status: str = "PENDING",
        surface_type: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Insert a new bet record and return the stored row dictionary."""
        clean_match = str(match_name).strip()
        if not clean_match:
            raise ValueError("El nom del partit no pot estar buit.")

        canon_market, market_group = normalize_market_group(market)
        norm_status = normalize_bet_status(status)

        odds_val = float(odds)
        stake_val = float(stake)
        if odds_val <= 1.0:
            raise ValueError(f"La quota ha de ser > 1.0 (rebut: {odds}).")
        if stake_val <= 0.0:
            raise ValueError(f"L'stake ha de ser positiu (rebut: {stake}).")

        line_val = float(line) if line is not None else None
        profit = compute_profit_units(norm_status, odds_val, stake_val)
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bets (
                    created_at, match_name, market, market_group,
                    line, odds, stake, status, profit_units, surface_type, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    clean_match,
                    canon_market,
                    market_group,
                    line_val,
                    odds_val,
                    stake_val,
                    norm_status,
                    profit,
                    surface_type,
                    notes,
                ),
            )
            bet_id = int(cur.lastrowid)
            conn.commit()

        return self.get_bet(bet_id)  # type: ignore[return-value]

    def update_bet_result(self, bet_id: int, status: str) -> dict[str, Any]:
        """Update an existing bet's outcome status and recompute profit_units."""
        bet = self.get_bet(bet_id)
        if bet is None:
            raise ValueError(f"No s'ha trobat cap aposta amb id={bet_id}.")

        norm_status = normalize_bet_status(status)
        profit = compute_profit_units(norm_status, float(bet["odds"]), float(bet["stake"]))

        with self._connect() as conn:
            conn.execute(
                "UPDATE bets SET status = ?, profit_units = ? WHERE id = ?",
                (norm_status, profit, int(bet_id)),
            )
            conn.commit()

        return self.get_bet(bet_id)  # type: ignore[return-value]

    def get_bet(self, bet_id: int) -> dict[str, Any] | None:
        """Fetch a single bet by id."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM bets WHERE id = ?", (int(bet_id),)).fetchone()
        return dict(row) if row is not None else None

    def list_bets(self, limit: int = 50) -> list[dict[str, Any]]:
        """List most recent logged bets."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bets ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _summarize_rows(rows: list[sqlite3.Row]) -> MarketSummary:
        total_bets = len(rows)
        wins = sum(1 for r in rows if r["status"] == "WON")
        losses = sum(1 for r in rows if r["status"] == "LOST")
        void_bets = sum(1 for r in rows if r["status"] == "VOID")
        pending_bets = sum(1 for r in rows if r["status"] == "PENDING")
        settled_bets = wins + losses

        total_staked = sum(float(r["stake"]) for r in rows if r["status"] in {"WON", "LOST"})
        net_profit = sum(float(r["profit_units"]) for r in rows if r["status"] in {"WON", "LOST"})

        win_rate_pct = (wins / settled_bets * 100.0) if settled_bets > 0 else 0.0
        yield_pct = (net_profit / total_staked * 100.0) if total_staked > 0 else 0.0

        return MarketSummary(
            total_bets=total_bets,
            settled_bets=settled_bets,
            pending_bets=pending_bets,
            void_bets=void_bets,
            wins=wins,
            losses=losses,
            win_rate_pct=win_rate_pct,
            total_staked=total_staked,
            net_profit=net_profit,
            yield_pct=yield_pct,
        )

    def get_stats(self) -> dict[str, Any]:
        """Compute overall and per-market (OVER, UNDER, H2H) performance stats."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM bets").fetchall()

        overall = self._summarize_rows(rows)
        by_market: dict[str, MarketSummary] = {}
        for mg in ("OVER", "UNDER", "H2H"):
            sub = [r for r in rows if r["market_group"] == mg]
            by_market[mg] = self._summarize_rows(sub)

        return {
            "overall": overall,
            "by_market": by_market,
        }
