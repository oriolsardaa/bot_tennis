"""Central configuration for Oracle ATP Aces Prediction (V3.0)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data" / "tml-data"
MODELS_DIR: Path = BASE_DIR / "models"
LOGS_DIR: Path = BASE_DIR / "logs"
REPORTS_DIR: Path = BASE_DIR / "reports"
BETS_DB_PATH: Path = BASE_DIR / "data" / "bets.db"

MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "oracle_v3_xgb.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "oracle_v3_xgb_metadata.json"
BOT_LOG_PATH: Path = LOGS_DIR / "bot.log"

ATP_CSV_FILES: tuple[str, ...] = (
    "2023.csv",
    "2024.csv",
    "2025.csv",
    "2026.csv",
    "ongoing_tourneys.csv",
)

# Load .env variables without exposing or hardcoding secrets
load_dotenv(BASE_DIR / ".env")


def get_telegram_token() -> str:
    """Return the Telegram bot token from environment variables."""
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def get_allowed_chat_ids() -> tuple[int, ...]:
    """Parse ALLOWED_CHAT_ID (single int or comma-separated ints) from environment."""
    raw = os.getenv("ALLOWED_CHAT_ID", "").strip()
    if not raw:
        return ()
    chat_ids: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            chat_ids.append(int(cleaned))
    return tuple(chat_ids)


# Schema & data cleaning rules
REQUIRED_ATP_COLUMNS: tuple[str, ...] = (
    "tourney_id",
    "tourney_name",
    "surface",
    "tourney_level",
    "indoor",
    "tourney_date",
    "match_num",
    "best_of",
    "round",
    "score",
    "winner_name",
    "loser_name",
    "winner_ht",
    "loser_ht",
    "winner_hand",
    "loser_hand",
    "w_ace",
    "w_svpt",
    "l_ace",
    "l_svpt",
    "w_SvGms",
    "l_SvGms",
)

CSV_TEXT_DTYPES: dict[str, str] = {
    "tourney_id": "string",
    "tourney_name": "string",
    "surface": "string",
    "tourney_level": "string",
    "indoor": "string",
    "winner_id": "string",
    "winner_entry": "string",
    "winner_name": "string",
    "winner_hand": "string",
    "winner_ioc": "string",
    "loser_id": "string",
    "loser_seed": "string",
    "loser_entry": "string",
    "loser_name": "string",
    "loser_hand": "string",
    "loser_ioc": "string",
    "score": "string",
    "round": "string",
}

VALID_SURFACES: tuple[str, ...] = ("Clay", "Grass", "Hard")
SURFACE_CANONICAL_MAP: dict[str, str] = {
    "clay": "Clay",
    "grass": "Grass",
    "hard": "Hard",
}
SURFACE_ENCODING: dict[str, int] = {
    "Clay": 0,
    "Grass": 1,
    "Hard": 2,
}

# Explicit indoor/outdoor overrides by tourney_id for tournaments with missing 'indoor'
# Verified in data/tml-data/2026.csv: 2026-429 (Stockholm ATP 250) has 2 rows with NaN indoor.
INDOOR_TOURNEY_OVERRIDES: dict[str, str] = {
    "2026-429": "I",
}

HAND_ENCODING: dict[str, int] = {
    "L": 0,
    "R": 1,
    "U": 2,
}

ROUND_ORDER: dict[str, int] = {
    "Q1": 1,
    "Q2": 2,
    "Q3": 3,
    "Q4": 4,
    "RR": 5,
    "R128": 6,
    "R64": 7,
    "R32": 8,
    "R16": 9,
    "QF": 10,
    "SF": 11,
    "BR": 12,
    "F": 13,
}

MIN_HEIGHT_CM: float = 150.0
MAX_HEIGHT_CM: float = 220.0
FALLBACK_HEIGHT_CM: float = 185.0
MIN_SVPT_FOR_EMA: int = 20

# Feature engineering & model parameters
EMA_SPAN_MEDIUM: int = 15
EMA_SPAN_SHORT: int = 5

DEFAULT_GLOBAL_ACE_RATE: float = 0.08
DEFAULT_GLOBAL_SVPT: float = 75.0
DEFAULT_SVPT_PER_GAME: float = 6.2

MODEL_FEATURES_V2: list[str] = [
    "Proj_Ace_15",
    "Proj_Ace_5",
    "P_Svpt_15",
    "P_Svpt_5",
    "Player_Height",
    "Opponent_Height",
    "P_Hand_Enc",
    "O_Hand_Enc",
    "Indoor",
    "Best_of",
    "Surface_Encoded",
]

# Winning feature set from Bloc 4A ablation (reports/v3_ablation.md)
MODEL_FEATURES_V3: list[str] = [
    "Proj_Ace_15_Sh",
    "Proj_Ace_5_Sh",
    "P_Ace_Rate_15_Sh",
    "P_Ace_Rate_5_Sh",
    "Opp_Allowed_15_Sh",
    "Opp_Allowed_5_Sh",
    "Opp_Ace_Rate_15_Sh",
    "P_Allowed_Rate_15_Sh",
    "P_Any_Ace_15",
    "Opp_Any_Allowed_15",
    "Surface_Global_Ace_Rate",
    "P_Svpt_15",
    "P_Svpt_5",
    "Player_Height",
    "Opponent_Height",
    "height_diff",
    "P_Hand_Enc",
    "O_Hand_Enc",
    "both_lefty",
    "hand_matchup",
    "Indoor",
    "Best_of",
    "Surface_Encoded",
    "days_since_surface_log",
    "days_since_any_log",
    "has_surface_history",
    "has_any_history",
    "surface_matches_log",
    "any_matches_log",
    "opp_days_since_surface_log",
    "opp_has_surface_history",
    "opp_surface_matches_log",
]

# Keep MODEL_FEATURES alias for backward compatibility with V2 tests
MODEL_FEATURES: list[str] = list(MODEL_FEATURES_V2)

RF_MODEL_PARAMS: dict[str, object] = {
    "n_estimators": 100,
    "max_depth": 9,
    "random_state": 42,
    "n_jobs": -1,
}

XGB_MODEL_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 20,
    "reg_lambda": 3.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
}

# Pre-match TotalJocs relative uncertainty (std / TotalJocs) for realistic variance
GAME_LENGTH_REL_STD_BO3: float = 0.16
GAME_LENGTH_REL_STD_BO5: float = 0.14


@dataclass(frozen=True)
class BettingConfig:
    """Editable betting rules configuration independent from ML model training."""

    # V2 margin rules (used when bookmaker odds are not supplied)
    over_stake_1u_margin: float = 1.5
    over_stake_2u_margin: float = 2.5

    under_stake_1u_min_margin: float = 1.5
    under_stake_2u_margin: float = 2.5

    global_under_min_margin: float = 5.0
    global_under_stake: float = 1.0

    h2h_close_max_margin: float = 1.5
    h2h_underdog_min_odds: float = 3.00
    h2h_underdog_stake: float = 0.5
    h2h_extreme_min_odds: float = 8.00
    h2h_extreme_stake: float = 0.2

    h2h_hidden_fav_min_margin: float = 2.5
    h2h_hidden_fav_min_odds: float = 1.80
    h2h_hidden_fav_max_odds: float = 2.20
    h2h_hidden_fav_stake: float = 1.0

    # V3 calibrated +EV rules (used when bookmaker odds ARE supplied)
    min_ev_pct: float = 0.04  # +4% minimum expected value
    ev_stake_1u_threshold: float = 0.08  # +8% EV -> 1.0U; +4%..+8% -> 0.5U
    ev_stake_2u_threshold: float = 0.15  # +15% EV -> max 1.5U conservative cap (2.0U with high confidence)
    kelly_fraction: float = 0.20  # Quarter/Fifth Kelly cap for conservative bankroll sizing
    max_stake_units: float = 2.0
    max_longshot_stake_units: float = 0.5  # Extra cap when odds > 3.00

    transition_warning_days: int = 14

    under_blacklist: tuple[str, ...] = field(
        default_factory=lambda: (
            "Matteo Berrettini",
            "Brandon Nakashima",
            "Giovanni Mpetshi Perricard",
            "Jan-Lennard Struff",
            "Alexander Zverev",
        )
    )


DEFAULT_BETTING_CONFIG = BettingConfig()
