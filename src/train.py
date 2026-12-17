"""Training pipeline and artifact persistence for Oracle ATP Aces Prediction."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
from sklearn.ensemble import RandomForestRegressor

from src.config import (
    ATP_CSV_FILES,
    DATA_DIR,
    MIN_SVPT_FOR_EMA,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURES,
    MODEL_METADATA_PATH,
    RF_MODEL_PARAMS,
)
from src.data_loader import load_raw_matches
from src.features import build_causal_features, fit_height_median, impute_heights

logger = logging.getLogger(__name__)
MODEL_VERSION = "oracle_v2_fixed"


def train_model_from_matches(
    df_matches,
    rf_params: dict[str, Any] | None = None,
    csv_files: Iterable[str] = ATP_CSV_FILES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train RandomForestRegressor on strictly causal features and build persistence bundle."""
    feature_result = build_causal_features(df_matches)
    df_feat = feature_result.df_features
    if df_feat.empty:
        raise ValueError("Feature DataFrame is empty; cannot train model.")

    # Exclude walkovers/defaults and tiny <20 svpt samples from Ace_Rate target training
    train_mask = (~df_feat["is_walkover_or_def"]) & (df_feat["Svpt_Made"] >= MIN_SVPT_FOR_EMA)
    df_train = df_feat.loc[train_mask].copy()
    if df_train.empty:
        raise ValueError("No valid training rows after filtering incomplete/short matches.")

    height_median = fit_height_median(df_train)
    df_train = impute_heights(df_train, height_median)

    X_train = df_train[MODEL_FEATURES]
    y_train = df_train["Ace_Rate"]

    params = dict(RF_MODEL_PARAMS if rf_params is None else rf_params)
    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "dataset_min_date": feature_result.inference_state["dataset_min_date"],
        "dataset_max_date": feature_result.inference_state["dataset_max_date"],
        "n_matches": int(len(df_matches)),
        "n_feature_rows": int(len(df_feat)),
        "n_train_rows": int(len(df_train)),
        "n_players": int(len(feature_result.inference_state["players"])),
        "height_median_train": float(height_median),
        "features": list(MODEL_FEATURES),
        "rf_params": params,
        "csv_files": list(csv_files),
    }

    artifact: dict[str, Any] = {
        "model": model,
        "metadata": metadata,
        "height_median": float(height_median),
        "feature_names": list(MODEL_FEATURES),
        "inference_state": feature_result.inference_state,
    }
    return artifact, metadata


def train_and_save(
    data_dir: Path | str = DATA_DIR,
    csv_files: Iterable[str] = ATP_CSV_FILES,
    artifact_path: Path | str = MODEL_ARTIFACT_PATH,
    metadata_path: Path | str = MODEL_METADATA_PATH,
    rf_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load CSV data, train Oracle V2-fixed model, and persist artifact + metadata JSON."""
    df_matches = load_raw_matches(data_dir=data_dir, csv_files=csv_files)
    artifact, metadata = train_model_from_matches(
        df_matches=df_matches,
        rf_params=rf_params,
        csv_files=csv_files,
    )

    out_artifact = Path(artifact_path)
    out_meta = Path(metadata_path)
    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, out_artifact, compress=3)
    out_meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Model saved to %s (%d train rows, data %s -> %s).",
        out_artifact,
        metadata["n_train_rows"],
        metadata["dataset_min_date"],
        metadata["dataset_max_date"],
    )
    return metadata


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    metadata = train_and_save()
    print(
        f"Entrenament completat ({metadata['model_version']}): "
        f"{metadata['n_train_rows']} files d'entrenament, "
        f"dades {metadata['dataset_min_date']} -> {metadata['dataset_max_date']}."
    )


if __name__ == "__main__":
    main()
