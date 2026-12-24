"""Tes invariant tahap training.

Mencakup artefak model yang dapat dimuat kembali, parameter terbaik yang
tercatat, aturan pemilihan berbasis F1 phishing validation dengan tie-break
accuracy, serta jaminan test tidak pernah dibaca.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from phishing.artifacts import read_json_artifact, sha256_file
from phishing.config import Config, load_config
from phishing.preprocess import FEATURE_COLUMNS
from phishing.split import stratified_split
from phishing.train import (
    BEST_PARAMS_FILENAME,
    CANDIDATE_DUMMY,
    CANDIDATE_ORDER,
    CANDIDATE_RANDOM_FOREST,
    CANDIDATE_SVM,
    RF_MODEL_FILENAME,
    SELECTED_MODEL_FILENAME,
    SUMMARY_FILENAME,
    SVM_MODEL_FILENAME,
    load_best_params,
    load_rf_model,
    load_selected_model,
    load_svm_model,
    load_train_summary,
    run_train,
    select_candidate,
)

from conftest import make_clean_frame

RF_GRID = {
    "n_estimators": [5, 10],
    "max_depth": [2, 4],
    "min_samples_leaf": [1],
}
SVM_GRID = {"C": [0.1, 1.0], "gamma": ["scale", 0.01]}


def write_train_config(
    path: Path,
    *,
    artifacts_dir: Path,
    seed: int = 42,
    cv_folds: int = 2,
    rf_grid: dict[str, list[object]] = RF_GRID,
    svm_grid: dict[str, list[object]] = SVM_GRID,
    log_dir: Path | None = None,
) -> Path:
    """Tulis konfigurasi TOML kecil dengan grid dan fold khusus tes."""
    base = path.parent
    text = f"""seed = {seed}

[paths]
raw_data = "{(base / "raw.csv").as_posix()}"
artifacts_dir = "{artifacts_dir.as_posix()}"
output_dir = "{(base / "output").as_posix()}"
samples_csv = "{(base / "profiles.csv").as_posix()}"
log_dir = "{(log_dir if log_dir is not None else base / "log").as_posix()}"

[split]
train = 0.70
validation = 0.15
test = 0.15

[tuning]
cv_folds = {cv_folds}

[tuning.random_forest]
n_estimators = {json.dumps(rf_grid["n_estimators"])}
max_depth = {json.dumps(rf_grid["max_depth"])}
min_samples_leaf = {json.dumps(rf_grid["min_samples_leaf"])}

[tuning.svm]
C = {json.dumps(svm_grid["C"])}
gamma = {json.dumps(svm_grid["gamma"])}
"""
    path.write_text(text, encoding="utf-8")
    return path


def prepare_artifacts(
    tmp_path: Path,
    *,
    with_test: bool = True,
    test_content: str | None = None,
) -> tuple[Config, Path]:
    """Siapkan artefak train/validation (dan test opsional) untuk tahap training."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    frame = make_clean_frame(160, 100)
    split = stratified_split(
        frame,
        train_ratio=0.70,
        validation_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    split_dir = tmp_path / "split"
    for name, frame in (
        ("train", split.train),
        ("validation", split.validation),
    ):
        (split_dir / name).mkdir(parents=True, exist_ok=True)
        frame.to_csv(split_dir / name / f"{name}.csv", index=False)
    if with_test:
        (split_dir / "test").mkdir(parents=True, exist_ok=True)
        if test_content is None:
            split.test.to_csv(split_dir / "test" / "test.csv", index=False)
        else:
            (split_dir / "test" / "test.csv").write_text(
                test_content, encoding="utf-8"
            )
    config_path = write_train_config(
        tmp_path / "train.toml", artifacts_dir=artifacts_dir
    )
    return load_config(config_path), artifacts_dir


def test_run_train_writes_loadable_artifacts_and_selection(tmp_path: Path) -> None:
    config, artifacts_dir = prepare_artifacts(tmp_path)
    result = run_train(config)

    expected = (
        SELECTED_MODEL_FILENAME,
        RF_MODEL_FILENAME,
        SVM_MODEL_FILENAME,
        BEST_PARAMS_FILENAME,
        SUMMARY_FILENAME,
    )
    for filename in expected:
        assert (artifacts_dir / filename).is_file(), filename

    assert result.selected_model in CANDIDATE_ORDER
    summary = load_train_summary(artifacts_dir)
    assert summary["selected_model"] == result.selected_model
    assert summary["selection"]["selected_model"] == result.selected_model
    assert summary["selection"]["metric"] == "f1_phishing"
    assert summary["selection"]["tie_break"] == "accuracy"
    assert summary["cv_folds"] == 2
    assert summary["seed"] == 42
    assert summary["test_read"] is False
    assert summary["test_locked"] is True
    assert set(summary["models"]) == set(CANDIDATE_ORDER)
    assert summary["models"][CANDIDATE_DUMMY]["cv"] is None
    for name in (CANDIDATE_RANDOM_FOREST, CANDIDATE_SVM):
        cv_metrics = summary["models"][name]["cv"]
        assert cv_metrics is not None
        assert 0.0 <= cv_metrics["f1_phishing"] <= 1.0
        assert 0.0 <= cv_metrics["accuracy"] <= 1.0
    for name in CANDIDATE_ORDER:
        validation_metrics = summary["models"][name]["validation"]
        for key in (
            "accuracy",
            "precision_phishing",
            "recall_phishing",
            "f1_phishing",
        ):
            assert key in validation_metrics

    assert summary["rows"]["train"] == 182
    assert summary["rows"]["validation"] == 39
    assert summary["rows"]["train_validation"] == 221

    validation = pd.read_csv(tmp_path / "split" / "validation" / "validation.csv")
    features = validation[list(FEATURE_COLUMNS)]
    selected = load_selected_model(artifacts_dir)
    predictions = selected.predict(features)
    assert len(predictions) == len(validation)
    assert set(predictions) <= {-1, 1}
    assert ("scaler" in selected.named_steps) == (
        result.selected_model == CANDIDATE_SVM
    )

    for loader in (load_rf_model, load_svm_model):
        model = loader(artifacts_dir)
        assert len(model.predict(features)) == len(validation)

    best = load_best_params(artifacts_dir)
    assert best["selected_model"] == result.selected_model
    assert set(best["candidates"]) == set(CANDIDATE_ORDER)
    assert best["candidates"][CANDIDATE_DUMMY] == {}
    rf_params = best["candidates"][CANDIDATE_RANDOM_FOREST]
    assert rf_params["classifier__n_estimators"] in RF_GRID["n_estimators"]
    assert rf_params["classifier__max_depth"] in RF_GRID["max_depth"]
    assert (
        rf_params["classifier__min_samples_leaf"]
        in RF_GRID["min_samples_leaf"]
    )
    svm_params = best["candidates"][CANDIDATE_SVM]
    assert svm_params["classifier__C"] in SVM_GRID["C"]
    assert svm_params["classifier__gamma"] in SVM_GRID["gamma"]

    log_path = Path(summary["log_path"])
    assert log_path.is_file()
    assert log_path.parent == tmp_path / "log"
    assert log_path.name.startswith("train-")
    log_text = log_path.read_text(encoding="utf-8")
    assert "Catatan eksekusi training" in log_text
    assert result.selected_model in log_text
    assert "F1 phishing" in log_text
    assert "validation" in log_text

    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert "train" in manifest["stages"]
    stage = manifest["stages"]["train"]
    assert stage["selected_model"] == result.selected_model
    assert stage["test_read"] is False
    fingerprints = {
        entry["path"]: entry["sha256"] for entry in stage["artifacts"]
    }
    for filename in expected:
        assert fingerprints[filename] == sha256_file(artifacts_dir / filename)


def test_select_candidate_uses_f1_then_accuracy() -> None:
    def metrics(f1_phishing: float, accuracy: float) -> dict[str, float]:
        return {"f1_phishing": f1_phishing, "accuracy": accuracy}

    # F1 phishing lebih tinggi menang walau accuracy lebih rendah.
    higher_f1 = {
        CANDIDATE_RANDOM_FOREST: metrics(0.80, 0.95),
        CANDIDATE_SVM: metrics(0.85, 0.80),
        CANDIDATE_DUMMY: metrics(0.40, 0.60),
    }
    assert select_candidate(higher_f1) == CANDIDATE_SVM

    # F1 sama: accuracy menjadi tie-break.
    higher_accuracy = {
        CANDIDATE_RANDOM_FOREST: metrics(0.85, 0.90),
        CANDIDATE_SVM: metrics(0.85, 0.89),
        CANDIDATE_DUMMY: metrics(0.40, 0.60),
    }
    assert select_candidate(higher_accuracy) == CANDIDATE_RANDOM_FOREST

    # F1 dan accuracy sama: urutan kandidat tetap; Dummy tidak menang seri.
    all_tied = {
        CANDIDATE_DUMMY: metrics(0.85, 0.90),
        CANDIDATE_SVM: metrics(0.85, 0.90),
        CANDIDATE_RANDOM_FOREST: metrics(0.85, 0.90),
    }
    assert select_candidate(all_tied) == CANDIDATE_RANDOM_FOREST


def test_train_succeeds_without_test_artifact(tmp_path: Path) -> None:
    config, artifacts_dir = prepare_artifacts(tmp_path, with_test=False)
    assert not (tmp_path / "split" / "test" / "test.csv").exists()

    result = run_train(config)

    assert result.selected_model in CANDIDATE_ORDER
    for filename in (
        SELECTED_MODEL_FILENAME,
        RF_MODEL_FILENAME,
        SVM_MODEL_FILENAME,
        BEST_PARAMS_FILENAME,
        SUMMARY_FILENAME,
    ):
        assert (artifacts_dir / filename).is_file()
    assert not (tmp_path / "split" / "test" / "test.csv").exists()


def test_train_never_reads_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, artifacts_dir = prepare_artifacts(
        tmp_path, test_content="bukan, csv, split\n1,2,3\n"
    )

    import phishing.split as split_module

    real_read_csv = split_module.read_csv_artifact
    read_names: list[str] = []

    def guarded_read(path, **kwargs):
        name = Path(path).name
        read_names.append(name)
        if name == "test.csv":
            raise AssertionError("tahap train membaca artifacts/test.csv")
        return real_read_csv(path, **kwargs)

    monkeypatch.setattr(split_module, "read_csv_artifact", guarded_read)

    result = run_train(config)

    assert result.selected_model in CANDIDATE_ORDER
    assert sorted(read_names) == ["train.csv", "validation.csv"]


def test_cli_train_subcommand(tmp_path: Path) -> None:
    config, _artifacts_dir = prepare_artifacts(tmp_path)
    config_path = config.source_path
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "phishing",
            "--config",
            str(config_path),
            "train",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    stdout = completed.stdout.lower()
    assert "training selesai" in stdout
    assert "test tidak dibaca" in stdout
