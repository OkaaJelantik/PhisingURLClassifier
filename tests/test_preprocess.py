"""Tes invariant tahap preprocessing (validasi skema, dedupe, artefak)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from phishing.artifacts import read_json_artifact, sha256_file
from phishing.config import load_config
from phishing.preprocess import (
    CLEAN_DATA_FILENAME,
    FEATURE_COLUMNS,
    INDEX_COLUMN,
    SUMMARY_FILENAME,
    TARGET_COLUMN,
    SchemaError,
    dedupe_patterns,
    run_preprocess,
    validate_schema,
)

from conftest import make_frame, make_row, write_config


def test_valid_schema_with_index_is_accepted(raw_frame: pd.DataFrame) -> None:
    validate_schema(raw_frame)


def test_schema_rejects_missing_required_column(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.drop(columns=["UsingIP"])
    with pytest.raises(SchemaError, match="UsingIP"):
        validate_schema(broken)


def test_schema_rejects_unknown_column(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.assign(Extra=1)
    with pytest.raises(SchemaError, match="Extra"):
        validate_schema(broken)


def test_schema_rejects_feature_outside_domain(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.copy()
    broken.loc[0, "LongURL"] = 2
    with pytest.raises(SchemaError, match="LongURL"):
        validate_schema(broken)


def test_schema_rejects_target_outside_domain(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.copy()
    broken.loc[0, TARGET_COLUMN] = 0
    with pytest.raises(SchemaError, match=TARGET_COLUMN):
        validate_schema(broken)


def test_schema_rejects_missing_values(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.copy()
    broken.loc[0, "HTTPS"] = None
    with pytest.raises(SchemaError, match="missing value"):
        validate_schema(broken)


def test_dedupe_majority_vote_and_tie_discard(
    raw_frame: pd.DataFrame, base_profile: tuple[int, ...]
) -> None:
    clean, summary = dedupe_patterns(raw_frame)

    assert INDEX_COLUMN not in clean.columns
    assert list(clean.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert len(clean) == 3
    assert not clean.duplicated(subset=list(FEATURE_COLUMNS)).any()

    # Pola A (3x1, 1x-1) -> 1; pola B (2x-1, 1x1) -> -1; pola D -> -1; pola C seri dibuang.
    by_profile = {
        tuple(int(value) for value in row[list(FEATURE_COLUMNS)]): int(row[TARGET_COLUMN])
        for _, row in clean.iterrows()
    }
    assert by_profile[base_profile] == 1
    assert by_profile[tuple(-value for value in base_profile)] == -1
    assert by_profile[(1,) * len(FEATURE_COLUMNS)] == -1
    assert (0,) * len(FEATURE_COLUMNS) not in by_profile

    assert summary["rows_raw"] == 10
    assert summary["patterns_raw"] == 4
    assert summary["duplicate_rows"] == 6
    assert summary["conflict_patterns"] == 3
    assert summary["tie_patterns"] == 1
    assert summary["rows_clean"] == 3
    assert summary["class_distribution"] == {"-1": 2, "1": 1}


def test_dedupe_keeps_single_label_patterns(raw_frame: pd.DataFrame) -> None:
    single = make_frame([make_row((0,) * len(FEATURE_COLUMNS), 1, 0)])
    clean, summary = dedupe_patterns(single)
    assert len(clean) == 1
    assert int(clean.iloc[0][TARGET_COLUMN]) == 1
    assert summary["conflict_patterns"] == 0
    assert summary["tie_patterns"] == 0


def test_run_preprocess_writes_artifacts_manifest_and_keeps_raw(
    tmp_path: Path, raw_csv: Path
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=raw_csv, artifacts_dir=artifacts_dir
    )
    config = load_config(config_path)

    raw_hash_before = sha256_file(raw_csv)
    result = run_preprocess(config)
    raw_hash_after = sha256_file(raw_csv)
    assert raw_hash_before == raw_hash_after

    assert result.clean_data_path == raw_csv.parent / CLEAN_DATA_FILENAME
    assert result.summary_path == artifacts_dir / SUMMARY_FILENAME
    assert result.manifest_path == artifacts_dir / "manifest.json"
    assert result.clean_data_path.is_file()
    assert result.summary_path.is_file()
    assert result.manifest_path.is_file()

    clean = pd.read_csv(result.clean_data_path)
    assert len(clean) == 3
    assert INDEX_COLUMN not in clean.columns

    summary = read_json_artifact(result.summary_path)
    assert summary["rows_clean"] == 3
    assert summary["tie_patterns"] == 1
    assert summary["raw_data_sha256"] == raw_hash_before

    manifest = read_json_artifact(result.manifest_path)
    assert manifest["seed"] == 42
    assert manifest["version"] == "0.1.0"
    assert manifest["config"]["seed"] == 42
    assert "preprocess" in manifest["stages"]
    fingerprints = {
        entry["path"]: entry["sha256"]
        for entry in manifest["stages"]["preprocess"]["artifacts"]
    }
    assert fingerprints[str(result.clean_data_path)] == hashlib.sha256(
        result.clean_data_path.read_bytes()
    ).hexdigest()
    assert fingerprints[SUMMARY_FILENAME] == hashlib.sha256(
        result.summary_path.read_bytes()
    ).hexdigest()
