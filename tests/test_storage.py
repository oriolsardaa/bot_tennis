"""Tests for SQLite betting persistence (/log, /stats) and safe CSV updater."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.update_data import fetch_and_replace_csv
from src.config import REQUIRED_ATP_COLUMNS
from src.storage import BetStorage


def test_sqlite_bet_storage_log_settle_and_stats(tmp_path):
    db_path = tmp_path / "bets.db"
    store = BetStorage(db_path)

    # Log 3 settled bets across OVER, UNDER, H2H + 1 pending
    b1 = store.log_bet("Sinner vs Alcaraz", "OVER_IND", 8.5, odds=1.90, stake=1.0, status="WON")
    b2 = store.log_bet("Zverev vs Humbert", "UNDER", 12.5, odds=1.80, stake=2.0, status="LOST")
    b3 = store.log_bet("Fritz vs Medvedev", "H2H", None, odds=3.20, stake=0.5, status="WON")
    b4 = store.log_bet("Hurkacz vs Paul", "OVER", 10.5, odds=1.85, stake=1.0, status="PENDING")

    assert b1["profit_units"] == pytest.approx(0.90)
    assert b2["profit_units"] == pytest.approx(-2.00)
    assert b3["profit_units"] == pytest.approx(1.10)
    assert b4["status"] == "PENDING"

    stats = store.get_stats()
    ov = stats["overall"]
    assert ov.total_bets == 4
    assert ov.settled_bets == 3
    assert ov.pending_bets == 1
    assert ov.wins == 2
    assert ov.losses == 1
    assert ov.total_staked == pytest.approx(3.5)
    assert ov.net_profit == pytest.approx(0.0)
    assert ov.yield_pct == pytest.approx(0.0)

    assert stats["by_market"]["OVER"].wins == 1
    assert stats["by_market"]["UNDER"].losses == 1
    assert stats["by_market"]["H2H"].net_profit == pytest.approx(1.10)

    # Settle pending bet as WON
    settled = store.update_bet_result(b4["id"], "GANADA")
    assert settled["status"] == "WON"
    assert settled["profit_units"] == pytest.approx(0.85)


def test_safe_data_updater_preserves_existing_file_on_invalid_input(tmp_path):
    target = tmp_path / "ongoing_tourneys.csv"
    target.write_text("original_header\noriginal_row\n", encoding="utf-8")

    # 1. Invalid schema source should fail and leave target untouched
    bad_src = tmp_path / "bad.csv"
    pd.DataFrame([{"wrong_col": 1}]).to_csv(bad_src, index=False)

    ok = fetch_and_replace_csv(str(bad_src), target, min_rows=1)
    assert ok is False
    assert target.read_text(encoding="utf-8") == "original_header\noriginal_row\n"

    # 2. Valid schema & >= min_rows should replace atomically
    good_row = {col: 1 for col in REQUIRED_ATP_COLUMNS}
    good_row["tourney_date"] = 20261116
    good_row["surface"] = "Hard"
    good_row["indoor"] = "I"
    good_row["score"] = "6-4 6-4"
    good_src = tmp_path / "good.csv"
    pd.DataFrame([good_row, good_row]).to_csv(good_src, index=False)

    ok2 = fetch_and_replace_csv(str(good_src), target, min_rows=2)
    assert ok2 is True
    loaded = pd.read_csv(target)
    assert len(loaded) == 2
