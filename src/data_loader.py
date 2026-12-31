"""Robust ATP CSV loading, schema validation, deduplication, and chronological ordering."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    ATP_CSV_FILES,
    CSV_TEXT_DTYPES,
    DATA_DIR,
    INDOOR_TOURNEY_OVERRIDES,
    MAX_HEIGHT_CM,
    MIN_HEIGHT_CM,
    REQUIRED_ATP_COLUMNS,
    ROUND_ORDER,
    SURFACE_CANONICAL_MAP,
)

logger = logging.getLogger(__name__)

_RET_PATTERN = re.compile(r"\bRET\b", re.IGNORECASE)
_WO_DEF_PATTERN = re.compile(r"\b(?:W/O|DEF|Walkover)\b", re.IGNORECASE)


def normalize_surface(value: object) -> str | None:
    """Normalize surface string to canonical 'Clay', 'Grass', or 'Hard'."""
    if value is None or pd.isna(value):
        return None
    cleaned = str(value).strip().lower()
    return SURFACE_CANONICAL_MAP.get(cleaned)


def normalize_indoor(value: object) -> str | None:
    """Normalize indoor indicator to 'I' or 'O', returning None if unknown/missing."""
    if value is None or pd.isna(value):
        return None
    cleaned = str(value).strip().upper()
    if cleaned in {"I", "INDOOR", "1", "1.0", "TRUE"}:
        return "I"
    if cleaned in {"O", "OUTDOOR", "0", "0.0", "FALSE"}:
        return "O"
    return None


def normalize_hand(value: object) -> str:
    """Normalize player hand to 'L', 'R', or 'U' (unknown)."""
    if value is None or pd.isna(value):
        return "U"
    cleaned = str(value).strip().upper()
    if cleaned in {"L", "R"}:
        return cleaned
    return "U"


def round_to_rank(value: object) -> int:
    """Map tournament round string to a strictly increasing intra-tournament rank."""
    if value is None or pd.isna(value):
        return 0
    cleaned = str(value).strip().upper()
    if cleaned in ROUND_ORDER:
        return ROUND_ORDER[cleaned]
    if cleaned.startswith("Q"):
        return 1
    return 0


def _validate_schema(df: pd.DataFrame, source_name: str) -> None:
    missing = [col for col in REQUIRED_ATP_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in {source_name}: {', '.join(missing)}"
        )


def _clean_height_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    invalid_mask = (numeric < MIN_HEIGHT_CM) | (numeric > MAX_HEIGHT_CM)
    if invalid_mask.any():
        logger.info("Coerced %d out-of-range height values to NaN.", int(invalid_mask.sum()))
        numeric = numeric.mask(invalid_mask, np.nan)
    return numeric


def load_raw_matches(
    data_dir: Path | str = DATA_DIR,
    csv_files: Iterable[str] = ATP_CSV_FILES,
    indoor_overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load, validate, clean, deduplicate, and chronologically sort ATP matches."""
    base_path = Path(data_dir)
    overrides = INDOOR_TOURNEY_OVERRIDES if indoor_overrides is None else indoor_overrides

    frames: list[pd.DataFrame] = []
    for filename in csv_files:
        file_path = base_path / filename
        if not file_path.exists():
            logger.warning("ATP CSV file not found, skipping: %s", file_path)
            continue

        df = pd.read_csv(
            file_path,
            dtype=CSV_TEXT_DTYPES,
            low_memory=False,
        )
        _validate_schema(df, filename)
        df = df.copy()
        df["source_file"] = filename
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No ATP CSV files loaded from {base_path}")

    raw = pd.concat(frames, ignore_index=True)
    initial_count = len(raw)

    # Parse tourney_date ONCE safely
    date_str = raw["tourney_date"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    raw["Date"] = pd.to_datetime(date_str, format="%Y%m%d", errors="coerce")
    nat_count = int(raw["Date"].isna().sum())
    if nat_count > 0:
        logger.warning("Dropping %d rows with invalid tourney_date.", nat_count)
        raw = raw.loc[raw["Date"].notna()].copy()

    # Numeric coercion for match identifiers and vital stats
    numeric_cols = [
        "match_num",
        "best_of",
        "w_ace",
        "w_svpt",
        "l_ace",
        "l_svpt",
        "w_SvGms",
        "l_SvGms",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw["winner_ht"] = _clean_height_series(raw["winner_ht"])
    raw["loser_ht"] = _clean_height_series(raw["loser_ht"])

    # Clean match_num and construct deterministic match_id
    missing_match_num = int(raw["match_num"].isna().sum())
    if missing_match_num > 0:
        logger.warning("Dropping %d rows with missing match_num.", missing_match_num)
        raw = raw.loc[raw["match_num"].notna()].copy()

    raw["match_num"] = raw["match_num"].astype("int64")
    raw["tourney_id"] = raw["tourney_id"].astype("string").str.strip()
    raw["tourney_name"] = raw["tourney_name"].astype("string").str.strip()
    raw["tourney_level"] = raw["tourney_level"].astype("string").str.strip()
    raw["winner_name"] = raw["winner_name"].astype("string").str.strip()
    raw["loser_name"] = raw["loser_name"].astype("string").str.strip()
    raw["score"] = raw["score"].fillna("").astype("string").str.strip()

    raw["match_id"] = raw["tourney_id"].astype(str) + "_" + raw["match_num"].astype(str)

    # Deduplicate overlapping files (e.g. yearly CSV vs ongoing_tourneys.csv)
    before_dedup = len(raw)
    raw = raw.drop_duplicates(subset=["match_id"], keep="first").copy()
    dedup_removed = before_dedup - len(raw)
    if dedup_removed > 0:
        logger.info("Removed %d duplicate rows by match_id.", dedup_removed)

    # Normalize surface and apply explicit indoor overrides before dropping missing conditions
    raw["Surface"] = raw["surface"].map(normalize_surface)
    raw["Indoor_Code"] = raw["indoor"].map(normalize_indoor)

    if overrides:
        override_series = raw["tourney_id"].astype(str).map(overrides)
        apply_mask = raw["Indoor_Code"].isna() & override_series.notna()
        if apply_mask.any():
            raw.loc[apply_mask, "Indoor_Code"] = override_series.loc[apply_mask]
            logger.info(
                "Applied explicit indoor overrides to %d rows (%s).",
                int(apply_mask.sum()),
                ", ".join(sorted(raw.loc[apply_mask, "tourney_id"].astype(str).unique())),
            )

    missing_surface = raw["Surface"].isna()
    if missing_surface.any():
        logger.info(
            "Dropping %d rows with missing/invalid surface (e.g. Davis Cup ties without surface).",
            int(missing_surface.sum()),
        )
        raw = raw.loc[~missing_surface].copy()

    missing_indoor = raw["Indoor_Code"].isna()
    if missing_indoor.any():
        dc_count = int((raw.loc[missing_indoor, "tourney_level"] == "D").sum())
        other_count = int(missing_indoor.sum()) - dc_count
        logger.info(
            "Dropping %d rows with missing indoor flag (%d Davis Cup, %d non-Davis Cup).",
            int(missing_indoor.sum()),
            dc_count,
            other_count,
        )
        raw = raw.loc[~missing_indoor].copy()

    # Drop matches lacking essential ace/svpt data or non-positive service points
    missing_stats = raw[["w_ace", "l_ace", "w_svpt", "l_svpt", "best_of"]].isna().any(axis=1)
    non_pos_svpt = (raw["w_svpt"] <= 0) | (raw["l_svpt"] <= 0)
    drop_stats_mask = missing_stats | non_pos_svpt
    if drop_stats_mask.any():
        logger.info(
            "Dropping %d rows missing aces/svpt/best_of or with svpt <= 0.",
            int(drop_stats_mask.sum()),
        )
        raw = raw.loc[~drop_stats_mask].copy()

    raw["best_of"] = raw["best_of"].astype("int64")
    raw["Indoor"] = (raw["Indoor_Code"] == "I").astype("int64")
    raw["Surface_Type"] = raw["Surface"].astype(str) + "_" + raw["Indoor_Code"].astype(str)

    raw["winner_hand_clean"] = raw["winner_hand"].map(normalize_hand)
    raw["loser_hand_clean"] = raw["loser_hand"].map(normalize_hand)

    raw["is_retirement"] = raw["score"].astype(str).str.contains(_RET_PATTERN, na=False)
    raw["is_walkover_or_def"] = raw["score"].astype(str).str.contains(_WO_DEF_PATTERN, na=False)
    raw["round_rank"] = raw["round"].map(round_to_rank).astype("int64")

    # Strict deterministic chronological sort
    raw = raw.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    logger.info(
        "Loaded %d valid ATP matches from %d raw rows (%s -> %s).",
        len(raw),
        initial_count,
        raw["Date"].min().strftime("%Y-%m-%d"),
        raw["Date"].max().strftime("%Y-%m-%d"),
    )
    return raw


def expand_to_player_rows(df_matches: pd.DataFrame) -> pd.DataFrame:
    """Expand each match into two player-perspective rows (winner and loser)."""
    if df_matches.empty:
        return pd.DataFrame()

    shared_cols = [
        "match_id",
        "Date",
        "tourney_id",
        "tourney_name",
        "tourney_level",
        "round",
        "round_rank",
        "match_num",
        "Surface",
        "Indoor",
        "Indoor_Code",
        "Surface_Type",
        "best_of",
        "score",
        "is_retirement",
        "is_walkover_or_def",
    ]

    winners = df_matches[shared_cols].copy()
    winners["Best_of"] = winners.pop("best_of")
    winners["Player"] = df_matches["winner_name"].astype(str)
    winners["Opponent"] = df_matches["loser_name"].astype(str)
    winners["Player_Height"] = df_matches["winner_ht"].astype("float64")
    winners["Opponent_Height"] = df_matches["loser_ht"].astype("float64")
    winners["Player_Hand"] = df_matches["winner_hand_clean"].astype(str)
    winners["Opponent_Hand"] = df_matches["loser_hand_clean"].astype(str)
    winners["Aces_Made"] = df_matches["w_ace"].astype("float64")
    winners["Svpt_Made"] = df_matches["w_svpt"].astype("float64")
    winners["Aces_Received"] = df_matches["l_ace"].astype("float64")
    winners["Svpt_Opponent"] = df_matches["l_svpt"].astype("float64")
    winners["SvGms_Made"] = df_matches["w_SvGms"].astype("float64")
    winners["SvGms_Opponent"] = df_matches["l_SvGms"].astype("float64")
    winners["is_winner"] = 1

    losers = df_matches[shared_cols].copy()
    losers["Best_of"] = losers.pop("best_of")
    losers["Player"] = df_matches["loser_name"].astype(str)
    losers["Opponent"] = df_matches["winner_name"].astype(str)
    losers["Player_Height"] = df_matches["loser_ht"].astype("float64")
    losers["Opponent_Height"] = df_matches["winner_ht"].astype("float64")
    losers["Player_Hand"] = df_matches["loser_hand_clean"].astype(str)
    losers["Opponent_Hand"] = df_matches["winner_hand_clean"].astype(str)
    losers["Aces_Made"] = df_matches["l_ace"].astype("float64")
    losers["Svpt_Made"] = df_matches["l_svpt"].astype("float64")
    losers["Aces_Received"] = df_matches["w_ace"].astype("float64")
    losers["Svpt_Opponent"] = df_matches["w_svpt"].astype("float64")
    losers["SvGms_Made"] = df_matches["l_SvGms"].astype("float64")
    losers["SvGms_Opponent"] = df_matches["w_SvGms"].astype("float64")
    losers["is_winner"] = 0

    combined = pd.concat([winners, losers], ignore_index=True)
    combined["Ace_Rate"] = combined["Aces_Made"] / combined["Svpt_Made"]
    combined["Ace_Allowed_Rate"] = combined["Aces_Received"] / combined["Svpt_Opponent"]
    combined["is_short_match"] = (combined["Svpt_Made"] < 20) | (combined["Svpt_Opponent"] < 20)

    combined = combined.sort_values(
        by=["Date", "tourney_id", "round_rank", "match_num", "match_id", "is_winner"],
        ascending=[True, True, True, True, True, False],
        kind="mergesort",
    ).reset_index(drop=True)

    return combined
