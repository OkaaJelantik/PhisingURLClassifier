"""Tes riwayat run append-only (tiket #24).

Fixture kecil hermetic: split sintetis, model RF/SVM yang sudah di-fit, dan
best_params.json agar entri riwayat dapat direkonstruksi dari artefak.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import pytest

from conftest import make_clean_frame, write_config

from phishing import evaluate, split, train
from phishing.artifacts import read_json_artifact
from phishing.config import Config, load_config
from phishing.history import (
    RUNS_FILENAME,
    build_run_entry,
    make_run_id,
    read_run_entries,
    runs_path,
)
from phishing.preprocess import FEATURE_COLUMNS, TARGET_COLUMN
from phishing.train import build_random_forest_pipeline, build_svm_pipeline


def _build_fixture(tmp_path: Path) -> tuple[Config, Path]:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    clean = make_clean_frame(100, 60)
    parts = split.stratified_split(
        clean,
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    split_dir = tmp_path / "split"
    for sub in split.SPLIT_SUBDIRS:
        (split_dir / sub).mkdir(parents=True, exist_ok=True)
    parts.train.to_csv(split_dir / "train" / split.TRAIN_FILENAME, index=False)
    parts.validation.to_csv(
        split_dir / "validation" / split.VALIDATION_FILENAME, index=False
    )
    parts.test.to_csv(split_dir / "test" / split.TEST_FILENAME, index=False)
    combined = pd.concat([parts.train, parts.validation], ignore_index=True)
    features = combined[list(FEATURE_COLUMNS)]
    target = combined[TARGET_COLUMN]
    rf = build_random_forest_pipeline(42)
    rf.set_params(
        classifier__n_estimators=5,
        classifier__max_depth=3,
        classifier__min_samples_leaf=1,
        classifier__n_jobs=1,
    )
    rf.fit(features, target)
    svm = build_svm_pipeline(42)
    svm.set_params(classifier__C=1.0, classifier__gamma="scale")
    svm.fit(features, target)
    for path, model in (
        (artifacts_dir / train.SELECTED_MODEL_FILENAME, rf),
        (artifacts_dir / train.RF_MODEL_FILENAME, rf),
        (artifacts_dir / train.SVM_MODEL_FILENAME, svm),
    ):
        with path.open("wb") as handle:
            pickle.dump(model, handle)
    best_params = {
        "selection_metric": "f1_phishing",
        "tie_break_metric": "accuracy",
        "selected_model": "random_forest",
        "candidates": {
            "random_forest": {
                "classifier__n_estimators": 5,
                "classifier__max_depth": 3,
                "classifier__min_samples_leaf": 1,
            },
            "svm": {"classifier__C": 1.0, "classifier__gamma": "scale"},
        },
    }
    (artifacts_dir / train.BEST_PARAMS_FILENAME).write_text(
        json.dumps(best_params), encoding="utf-8"
    )
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=tmp_path / "raw_never_read.csv",
        artifacts_dir=artifacts_dir,
        output_dir=tmp_path / "output",
        samples_csv=tmp_path / "samples.csv",
    )
    return load_config(config_path), artifacts_dir


def test_two_evaluations_append_two_lines_and_old_line_stays_unchanged(
    tmp_path: Path,
) -> None:
    config, artifacts_dir = _build_fixture(tmp_path)
    assert not runs_path(artifacts_dir).exists()

    first = evaluate.run_evaluate(config)
    first_bytes = runs_path(artifacts_dir).read_bytes()
    first_lines = first_bytes.decode("utf-8").splitlines()
    assert len(first_lines) == 1
    assert first.history_count == 1

    second = evaluate.run_evaluate(config)
    second_lines = runs_path(artifacts_dir).read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(second_lines) == 2
    # Baris lama tidak boleh berubah sedikit pun.
    assert runs_path(artifacts_dir).read_bytes().startswith(first_bytes)
    assert second.history_count == 2

    entries = read_run_entries(artifacts_dir)
    assert len(entries) == 2
    assert entries[0] == first.history_entry
    assert entries[1] == second.history_entry
    assert entries[0]["run_id"] != entries[1]["run_id"]
    # Urutan baris = urutan append.
    assert [len(line) for line in first_lines] == [
        len(json.dumps(entries[0], ensure_ascii=False, separators=(",", ":")))
    ]


def test_entry_is_reconstructible_from_metrics_and_manifest(
    tmp_path: Path,
) -> None:
    config, artifacts_dir = _build_fixture(tmp_path)
    result = evaluate.run_evaluate(config)
    metrics = read_json_artifact(artifacts_dir / evaluate.METRICS_FILENAME)
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    entry = read_run_entries(artifacts_dir)[-1]

    assert entry == build_run_entry(metrics, manifest, run_id=entry["run_id"])

    assert entry["seed"] == 42
    assert entry["split"] == {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
    }
    assert entry["selected_model"] == metrics["selected_model"]
    assert entry["hyperparameters"] == metrics[
        "selected_hyperparameters"
    ]
    assert entry["hyperparameters"]["classifier__n_estimators"] == 5
    assert entry["config_sha256"] == manifest["config_sha256"]
    assert entry["test_rows"] == metrics["rows"]["test"]

    confusion = metrics["test"]["confusion_matrix"]
    metrics_block = entry["metrics"]
    assert metrics_block["accuracy"] == pytest.approx(
        metrics["test"]["accuracy"]
    )
    assert metrics_block["precision_phishing"] == pytest.approx(
        metrics["test"]["precision"]["-1"]
    )
    assert metrics_block["recall_phishing"] == pytest.approx(
        metrics["test"]["recall"]["-1"]
    )
    assert metrics_block["f1_phishing"] == pytest.approx(
        metrics["test"]["f1"]["-1"]
    )
    assert metrics_block["f1_macro"] == pytest.approx(
        metrics["test"]["macro"]["f1"]
    )
    assert metrics_block["roc_auc"] == pytest.approx(
        metrics["roc_auc"]["selected"]
    )
    assert metrics_block["average_precision"] == pytest.approx(
        metrics["average_precision"]["selected"]
    )
    assert metrics_block["tp"] == confusion["tp_phishing"]
    assert metrics_block["fn"] == confusion["fn_phishing"]
    assert metrics_block["fp"] == confusion["fp_phishing"]
    assert metrics_block["tn"] == confusion["tn_legitimate"]
    assert entry["acceptance_passed"] == metrics["acceptance"]["passed"]
    assert entry["acceptance"]["passed"] == metrics["acceptance"]["passed"]
    assert entry["acceptance"]["failed_criteria"] == metrics[
        "acceptance"
    ]["failed_criteria"]
    assert entry["acceptance"]["criteria"] == metrics["acceptance"][
        "criteria"
    ]
    assert result.history_path == artifacts_dir / RUNS_FILENAME


def test_run_ids_are_unique_in_same_second_for_same_or_different_seed() -> None:
    finished_at = "2026-12-24T10:00:00+00:00"
    id_a = make_run_id(finished_at, 42, set())
    id_b = make_run_id(finished_at, 7, set())
    assert id_a != id_b
    assert "42" in id_a and "7" in id_b
    assert "20261224T100000Z" in id_a

    # Seed sama pada detik yang sama tetap unik lewat akhiran.
    id_c = make_run_id(finished_at, 42, {id_a})
    assert id_c != id_a
    id_d = make_run_id(finished_at, 42, {id_a, id_c})
    assert len({id_a, id_b, id_c, id_d}) == 4
