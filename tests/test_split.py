"""Tes invariant tahap split (deterministik, terstratifikasi, tanpa overlap)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from phishing.artifacts import read_json_artifact, sha256_file
from phishing.config import load_config
from phishing.preprocess import (
    CLEAN_DATA_FILENAME,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    run_preprocess,
)
from phishing.split import (
    SUMMARY_FILENAME,
    TEST_FILENAME,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    SplitError,
    load_split,
    load_test,
    load_train_validation,
    run_split,
    stratified_split,
    validate_clean_data,
)

from conftest import make_clean_frame, write_config


def _pattern_set(frame: pd.DataFrame) -> set[tuple[int, ...]]:
    return {
        tuple(int(value) for value in row)
        for row in frame[list(FEATURE_COLUMNS)].itertuples(index=False, name=None)
    }


def _split(frame: pd.DataFrame, seed: int = 42):
    return stratified_split(
        frame, train_ratio=0.70, validation_ratio=0.15, test_ratio=0.15, seed=seed
    )


def _prepare(tmp_path: Path, frame: pd.DataFrame, *, seed: int = 42):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(tmp_path / CLEAN_DATA_FILENAME, index=False)
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=tmp_path / "raw.csv",
        artifacts_dir=artifacts_dir,
        seed=seed,
    )
    return load_config(config_path), artifacts_dir


def test_split_is_deterministic_for_same_seed() -> None:
    clean = make_clean_frame(200, 100)

    first = _split(clean, seed=42)
    second = _split(clean, seed=42)

    pd.testing.assert_frame_equal(first.train, second.train)
    pd.testing.assert_frame_equal(first.validation, second.validation)
    pd.testing.assert_frame_equal(first.test, second.test)


def test_split_changes_with_different_seed() -> None:
    clean = make_clean_frame(200, 100)

    first = _split(clean, seed=42)
    second = _split(clean, seed=7)

    assert _pattern_set(first.test) != _pattern_set(second.test)
    assert _pattern_set(first.train) != _pattern_set(second.train)


def test_split_sizes_follow_ratios() -> None:
    clean = make_clean_frame(200, 100)
    split = _split(clean)

    assert len(split.train) + len(split.validation) + len(split.test) == len(clean)
    assert len(split.train) == 210
    assert len(split.validation) == 45
    assert len(split.test) == 45


def test_split_is_stratified() -> None:
    clean = make_clean_frame(200, 100)
    split = _split(clean)
    overall_phishing = (clean[TARGET_COLUMN] == -1).mean()

    for part in (split.train, split.validation, split.test):
        assert (part[TARGET_COLUMN] == -1).mean() == pytest.approx(
            overall_phishing, abs=0.01
        )
        assert (part[TARGET_COLUMN] == 1).mean() == pytest.approx(
            1 - overall_phishing, abs=0.01
        )


def test_split_has_no_feature_pattern_overlap() -> None:
    clean = make_clean_frame(200, 100)
    split = _split(clean)

    patterns = {
        "train": _pattern_set(split.train),
        "validation": _pattern_set(split.validation),
        "test": _pattern_set(split.test),
    }
    assert patterns["train"] & patterns["validation"] == set()
    assert patterns["train"] & patterns["test"] == set()
    assert patterns["validation"] & patterns["test"] == set()
    assert patterns["train"] | patterns["validation"] | patterns["test"] == _pattern_set(
        clean
    )


def test_split_keeps_columns_and_drops_index() -> None:
    split = _split(make_clean_frame(60, 40))

    for part in (split.train, split.validation, split.test):
        assert list(part.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
        assert "Index" not in part.columns
        assert not part.duplicated(subset=list(FEATURE_COLUMNS)).any()
        assert part.index.tolist() == list(range(len(part)))


def test_split_small_fixture_keeps_all_sets_non_empty() -> None:
    # 3 baris: 2 phishing + 1 legitimate; stratifikasi ketat mustahil,
    # tetapi ketiga himpunan tetap harus terisi.
    clean = make_clean_frame(2, 1)
    split = _split(clean)

    assert len(split.train) >= 1
    assert len(split.validation) >= 1
    assert len(split.test) >= 1
    assert len(split.train) + len(split.validation) + len(split.test) == 3
    patterns = (
        _pattern_set(split.train)
        | _pattern_set(split.validation)
        | _pattern_set(split.test)
    )
    assert patterns == _pattern_set(clean)


def test_split_edge_class_count_keeps_all_sets_non_empty() -> None:
    # Minoritas hanya 1 sampel: tetap tidak boleh crash.
    clean = make_clean_frame(9, 1)
    split = _split(clean)

    assert len(split.train) >= 1
    assert len(split.validation) >= 1
    assert len(split.test) >= 1
    assert len(split.train) + len(split.validation) + len(split.test) == len(clean)
    assert (
        _pattern_set(split.train)
        | _pattern_set(split.validation)
        | _pattern_set(split.test)
    ) == _pattern_set(clean)


def test_split_rejects_too_few_rows() -> None:
    with pytest.raises(SplitError, match="minimal 3"):
        _split(make_clean_frame(1, 1))


def test_split_rejects_duplicate_patterns() -> None:
    clean = make_clean_frame(10, 10)
    duplicated = pd.concat([clean, clean.iloc[[0]]], ignore_index=True)

    with pytest.raises(SplitError, match="duplikat"):
        _split(duplicated)


def test_validate_clean_data_rejects_missing_and_index_columns() -> None:
    clean = make_clean_frame(10, 10)

    with pytest.raises(SplitError, match="UsingIP"):
        validate_clean_data(clean.drop(columns=["UsingIP"]))
    with pytest.raises(SplitError, match="Index"):
        validate_clean_data(clean.assign(Index=range(len(clean))))


def test_run_split_writes_artifacts_and_manifest(tmp_path: Path) -> None:
    clean = make_clean_frame(200, 100)
    config, artifacts_dir = _prepare(tmp_path, clean)

    result = run_split(config)

    split_dir = tmp_path / "split"
    train_path = split_dir / "train" / TRAIN_FILENAME
    validation_path = split_dir / "validation" / VALIDATION_FILENAME
    test_path = split_dir / "test" / TEST_FILENAME
    summary_path = artifacts_dir / SUMMARY_FILENAME
    assert result.train_path == train_path
    assert result.validation_path == validation_path
    assert result.test_path == test_path
    assert result.summary_path == summary_path
    for path in (train_path, validation_path, test_path, summary_path):
        assert path.is_file()

    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    test = pd.read_csv(test_path)
    assert len(train) == 210
    assert len(validation) == 45
    assert len(test) == 45
    assert "Index" not in train.columns

    summary = read_json_artifact(summary_path)
    assert summary["seed"] == 42
    assert summary["ratios"] == {"train": 0.7, "validation": 0.15, "test": 0.15}
    assert summary["rows"] == {"train": 210, "validation": 45, "test": 45}
    assert summary["rows_clean"] == 300
    assert summary["source_sha256"] == sha256_file(config.paths.raw_data.parent / CLEAN_DATA_FILENAME)
    assert summary["test_locked"] is True
    assert summary["class_distribution"]["train"] == {"-1": 140, "1": 70}
    assert summary["class_distribution"]["validation"] == {"-1": 30, "1": 15}
    assert summary["class_distribution"]["test"] == {"-1": 30, "1": 15}

    manifest = read_json_artifact(result.manifest_path)
    stage = manifest["stages"]["split"]
    assert stage["seed"] == 42
    assert stage["ratios"] == {"train": 0.7, "validation": 0.15, "test": 0.15}
    assert stage["rows"] == {"train": 210, "validation": 45, "test": 45}
    assert stage["source_sha256"] == sha256_file(config.paths.raw_data.parent / CLEAN_DATA_FILENAME)
    fingerprints = {
        entry["path"]: entry["sha256"]
        for entry in stage["artifacts"]
    }
    for filename, path in (
        (TRAIN_FILENAME, train_path),
        (VALIDATION_FILENAME, validation_path),
        (TEST_FILENAME, test_path),
        (SUMMARY_FILENAME, summary_path),
    ):
        if filename in fingerprints:
            assert fingerprints[filename] == sha256_file(path)
    assert fingerprints[str(train_path)] == sha256_file(train_path)
    assert fingerprints[str(validation_path)] == sha256_file(validation_path)
    assert fingerprints[str(test_path)] == sha256_file(test_path)


def test_run_split_after_preprocess_preserves_manifest(
    tmp_path: Path, raw_csv: Path
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=raw_csv, artifacts_dir=artifacts_dir
    )
    config = load_config(config_path)

    run_preprocess(config)
    result = run_split(config)

    manifest = read_json_artifact(result.manifest_path)
    assert "preprocess" in manifest["stages"]
    assert "split" in manifest["stages"]
    # Fixture kecil berisi 3 pola unik -> 1 baris per himpunan.
    assert result.summary["rows"] == {"train": 1, "validation": 1, "test": 1}
    assert result.summary["rows_clean"] == 3


def test_run_split_missing_clean_data_raises(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=tmp_path / "raw.csv",
        artifacts_dir=tmp_path / "artifacts",
    )
    config = load_config(config_path)

    with pytest.raises(FileNotFoundError, match="preprocess"):
        run_split(config)


def test_load_helpers_read_split_artifacts(tmp_path: Path) -> None:
    clean = make_clean_frame(200, 100)
    config, artifacts_dir = _prepare(tmp_path, clean)
    result = run_split(config)

    loaded = load_split(config)
    train_only, validation_only = load_train_validation(config)
    test_only = load_test(config)

    pd.testing.assert_frame_equal(loaded.train, pd.read_csv(result.train_path))
    pd.testing.assert_frame_equal(loaded.validation, pd.read_csv(result.validation_path))
    pd.testing.assert_frame_equal(loaded.test, pd.read_csv(result.test_path))
    pd.testing.assert_frame_equal(train_only, loaded.train)
    pd.testing.assert_frame_equal(validation_only, loaded.validation)
    pd.testing.assert_frame_equal(test_only, loaded.test)
