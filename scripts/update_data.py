"""Safe ATP data updater: downloads and validates schema/row counts before atomic replacement."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path
from typing import Sequence

import pandas as pd
import requests

from src.config import BOT_LOG_PATH, DATA_DIR, LOGS_DIR, REQUIRED_ATP_COLUMNS

logger = logging.getLogger(__name__)

# Default upstream TML ATP dataset URLs (can be overridden via CLI flags or env)
DEFAULT_TML_BASE_URL = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master"
DEFAULT_ONGOING_URL = f"{DEFAULT_TML_BASE_URL}/ongoing_tourneys.csv"
DEFAULT_YEAR_URL = f"{DEFAULT_TML_BASE_URL}/2026.csv"


def configure_update_logging(log_path: Path | str = LOGS_DIR / "update_data.log") -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if not root.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.setLevel(logging.INFO)
        root.addHandler(fh)
        root.addHandler(sh)


def validate_atp_csv(
    csv_path: Path,
    min_rows: int = 1,
    required_columns: Sequence[str] = REQUIRED_ATP_COLUMNS,
) -> pd.DataFrame:
    """Validate that a candidate CSV exists, parses cleanly, meets schema and min_rows."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise ValueError(f"El fitxer {csv_path} no existeix o és buit.")

    df = pd.read_csv(csv_path, low_memory=False)
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Esquema invàlid a {csv_path.name}; falten columnes: {missing_cols}")

    if len(df) < min_rows:
        raise ValueError(
            f"Files insuficients a {csv_path.name}: {len(df)} < mínim requerit ({min_rows})."
        )

    dates = pd.to_datetime(
        df["tourney_date"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True),
        format="%Y%m%d",
        errors="coerce",
    )
    bad_dates = int(dates.isna().sum())
    if bad_dates > 0:
        raise ValueError(f"Dates invàlides detectades a {csv_path.name}: {bad_dates} files NaT.")

    return df


def fetch_and_replace_csv(
    source: str,
    target_path: Path,
    min_rows: int = 1,
    timeout_seconds: int = 20,
) -> bool:
    """Download/read source CSV into a temp file, validate, and atomically replace target_path.

    Never overwrites target_path (or existing model artifacts) on any error.
    Returns True if replaced successfully, False otherwise.
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".csv.tmp", dir=target_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if source.startswith(("http://", "https://")):
            logger.info("Descarregant dades des de %s ...", source)
            resp = requests.get(source, timeout=timeout_seconds)
            resp.raise_for_status()
            tmp_path.write_bytes(resp.content)
        else:
            src_path = Path(source)
            if not src_path.exists():
                raise FileNotFoundError(f"Font local no trobada: {src_path}")
            tmp_path.write_bytes(src_path.read_bytes())

        df = validate_atp_csv(tmp_path, min_rows=min_rows)
        os.replace(tmp_path, target_path)
        logger.info(
            "Actualitzat %s correctament (%d files validades).",
            target_path,
            len(df),
        )
        return True
    except Exception as exc:
        logger.exception(
            "Error actualitzant %s des de %s. Es manté intacta la versió anterior: %s",
            target_path,
            source,
            exc,
        )
        return False
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main() -> int:
    configure_update_logging()
    parser = argparse.ArgumentParser(description="Actualització segura dels CSV ATP.")
    parser.add_argument("--ongoing-url", default=DEFAULT_ONGOING_URL)
    parser.add_argument("--ongoing-min-rows", type=int, default=1)
    parser.add_argument("--year-url", default="", help="Opcional: URL del CSV anual (ex. 2026.csv)")
    parser.add_argument("--year-file", default="2026.csv")
    parser.add_argument("--year-min-rows", type=int, default=100)
    args = parser.parse_args()

    ok = fetch_and_replace_csv(
        source=args.ongoing_url,
        target_path=DATA_DIR / "ongoing_tourneys.csv",
        min_rows=args.ongoing_min_rows,
    )
    if args.year_url:
        ok_year = fetch_and_replace_csv(
            source=args.year_url,
            target_path=DATA_DIR / args.year_file,
            min_rows=args.year_min_rows,
        )
        ok = ok and ok_year

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
