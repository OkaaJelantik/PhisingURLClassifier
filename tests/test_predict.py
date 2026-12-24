"""Tes invariant tahap prediksi profil sampel."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pickle
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from phishing.artifacts import read_json_artifact, sha256_file
from phishing.config import Config, load_config
from phishing.predict import (
    CORRECT_COLUMN,
    PREDICTED_CODE_COLUMN,
    PREDICTED_LABEL_COLUMN,
    PREDICTIONS_FILENAME,
    PHISHING_SCORE_COLUMN,
    PROFILE_ID_COLUMN,
    SUMMARY_FILENAME,
    TRUE_CLASS_COLUMN,
    PredictError,
    run_predict,
    validate_profile_frame,
)
from phishing.preprocess import FEATURE_COLUMNS, TARGET_COLUMN

from conftest import write_config

ROOT = Path(__file__).resolve().parents[1]

LEGIT_PROFILE = [1] * len(FEATURE_COLUMNS)
PHISHING_PROFILE = [-1] * len(FEATURE_COLUMNS)


def fit_tiny_model(path: Path) -> None:
    """Latih dan simpan model kecil yang hermetik untuk tes predict."""
    rows: list[list[int]] = []
    labels: list[int] = []
    for _ in range(10):
        rows.append(LEGIT_PROFILE)
        labels.append(1)
        rows.append(PHISHING_PROFILE)
        labels.append(-1)
    alternating = [
        1 if index % 2 == 0 else -1 for index in range(len(FEATURE_COLUMNS))
    ]
    rows.append(alternating)
    labels.append(1)
    rows.append([-value for value in alternating])
    labels.append(-1)

    model = Pipeline(
        [
            (
                "classifier",
                RandomForestClassifier(random_state=0, n_estimators=10),
            )
        ]
    )
    model.fit(pd.DataFrame(rows, columns=list(FEATURE_COLUMNS)), labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle)


def fit_tiny_svm_model(path: Path) -> None:
    """Latih dan simpan model SVM kecil (tanpa predict_proba)."""
    rows: list[list[int]] = []
    labels: list[int] = []
    for _ in range(10):
        rows.append(LEGIT_PROFILE)
        labels.append(1)
        rows.append(PHISHING_PROFILE)
        labels.append(-1)
    alternating = [
        1 if index % 2 == 0 else -1 for index in range(len(FEATURE_COLUMNS))
    ]
    rows.append(alternating)
    labels.append(1)
    rows.append([-value for value in alternating])
    labels.append(-1)

    model = Pipeline(
        [("classifier", SVC(C=1.0, gamma="scale", random_state=0))]
    )
    model.fit(pd.DataFrame(rows, columns=list(FEATURE_COLUMNS)), labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle)


def profile_row(profile: str, values: list[int], label: int) -> dict[str, object]:
    row: dict[str, object] = {PROFILE_ID_COLUMN: profile}
    row.update(dict(zip(FEATURE_COLUMNS, values)))
    row[TARGET_COLUMN] = label
    return row


def default_profile_rows() -> list[dict[str, object]]:
    return [
        profile_row("Phising32Source", PHISHING_PROFILE, -1),
        profile_row("ISA", LEGIT_PROFILE, 1),
        profile_row("phishunt", [0] * len(FEATURE_COLUMNS), -1),
    ]


def write_profiles(
    path: Path,
    rows: list[dict[str, object]],
    *,
    include_class: bool = True,
) -> Path:
    frame = pd.DataFrame(rows)
    if not include_class:
        frame = frame.drop(columns=[TARGET_COLUMN])
    frame.to_csv(path, index=False)
    return path


def prepare(
    tmp_path: Path,
    *,
    rows: list[dict[str, object]] | None = None,
    include_class: bool = True,
    test_content: str | None = None,
) -> tuple[Config, Path, Path]:
    """Siapkan model terpilih, CSV profil, dan konfigurasi hermetik."""
    artifacts_dir = tmp_path / "artifacts"
    fit_tiny_model(artifacts_dir / "model_selected.pkl")
    profiles_path = tmp_path / "profiles.csv"
    write_profiles(
        profiles_path,
        rows if rows is not None else default_profile_rows(),
        include_class=include_class,
    )
    if test_content is not None:
        test_dir = tmp_path / "split" / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / "test.csv").write_text(test_content, encoding="utf-8")
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=tmp_path / "raw-data-tidak-dipakai.csv",
        artifacts_dir=artifacts_dir,
        samples_csv=profiles_path,
        log_dir=tmp_path / "log",
    )
    return load_config(config_path), artifacts_dir, profiles_path


def test_predict_writes_artifacts_labels_and_manifest(tmp_path: Path) -> None:
    config, artifacts_dir, profiles_path = prepare(tmp_path)
    input_hash = sha256_file(profiles_path)

    result = run_predict(config)

    assert result.predictions_path == artifacts_dir / PREDICTIONS_FILENAME
    assert result.summary_path == artifacts_dir / SUMMARY_FILENAME
    assert result.manifest_path == artifacts_dir / "manifest.json"
    for path in (
        result.predictions_path,
        result.summary_path,
        result.manifest_path,
    ):
        assert path.is_file()
    assert not (tmp_path / "split" / "test" / "test.csv").exists()
    assert sha256_file(profiles_path) == input_hash

    predictions = pd.read_csv(result.predictions_path)
    assert list(predictions.columns) == [
        PROFILE_ID_COLUMN,
        TRUE_CLASS_COLUMN,
        PREDICTED_CODE_COLUMN,
        PREDICTED_LABEL_COLUMN,
        CORRECT_COLUMN,
        PHISHING_SCORE_COLUMN,
    ]
    assert len(predictions) == 3
    assert set(predictions[PROFILE_ID_COLUMN]) == {
        "Phising32Source",
        "ISA",
        "phishunt",
    }
    assert set(predictions[PREDICTED_CODE_COLUMN]) <= {-1, 1}
    expected_labels = predictions[PREDICTED_CODE_COLUMN].map(
        {-1: "Phishing", 1: "Legitimate"}
    )
    assert predictions[PREDICTED_LABEL_COLUMN].tolist() == expected_labels.tolist()
    assert set(predictions[CORRECT_COLUMN]) <= {"yes", "no"}
    by_profile = predictions.set_index(PROFILE_ID_COLUMN)[PREDICTED_CODE_COLUMN]
    assert by_profile["Phising32Source"] == -1
    assert by_profile["ISA"] == 1

    # Skor phishing 0..1 sama dengan probabilitas kelas -1 model terpilih,
    # dan konsisten dengan label prediksi (phishing bila skor >= 0.5).
    with (artifacts_dir / "model_selected.pkl").open("rb") as handle:
        model = pickle.load(handle)
    profile_frame = pd.read_csv(profiles_path)
    expected_scores = model.predict_proba(
        profile_frame[list(FEATURE_COLUMNS)]
    )[:, list(model.classes_).index(-1)]
    assert predictions[PHISHING_SCORE_COLUMN].between(0.0, 1.0).all()
    assert predictions[PHISHING_SCORE_COLUMN].tolist() == pytest.approx(
        expected_scores.tolist()
    )

    summary = read_json_artifact(result.summary_path)
    assert result.summary == summary
    assert summary["rows"] == 3
    assert summary["input_path"] == str(profiles_path)
    assert summary["model_source"] == "model_selected.pkl"
    assert summary["model"]["source"] == "model_selected.pkl"
    assert summary["model"]["name"]
    assert summary["test_read"] is False
    assert summary["test_locked"] is True
    assert len(summary["predictions"]) == 3
    assert all(
        set(entry) >= {
            "profile",
            "true_class",
            "predicted_code",
            "predicted_label",
            "correct",
            "phishing_score",
        }
        for entry in summary["predictions"]
    )
    summary_scores = {
        entry["profile"]: entry["phishing_score"]
        for entry in summary["predictions"]
    }
    for row in predictions.itertuples(index=False):
        assert 0.0 <= summary_scores[row.profile] <= 1.0
        assert summary_scores[row.profile] == pytest.approx(
            row.phishing_score
        )

    log_path = Path(summary["log_path"])
    assert log_path.parent == tmp_path / "log"
    assert log_path.name.startswith("predict-")
    assert log_path.suffix == ".md"
    log_text = log_path.read_text(encoding="utf-8")
    assert "# Catatan eksekusi prediksi" in log_text
    assert summary["model_name"] in log_text
    for entry in summary["predictions"]:
        assert entry["profile"] in log_text
    assert summary["result_hash"] in log_text
    assert summary["result_hash"] != sha256_file(result.summary_path)
    assert isinstance(summary["result_hash"], str)
    assert len(summary["result_hash"]) == 64

    manifest = read_json_artifact(result.manifest_path)
    assert "predict" in manifest["stages"]
    fingerprints = {
        entry["path"]: entry["sha256"]
        for entry in manifest["stages"]["predict"]["artifacts"]
    }
    assert fingerprints[PREDICTIONS_FILENAME] == sha256_file(result.predictions_path)
    assert fingerprints[SUMMARY_FILENAME] == sha256_file(result.summary_path)
    assert manifest["stages"]["predict"]["rows"] == 3
    assert manifest["stages"]["predict"]["test_read"] is False
    manifest_scores = {
        entry["profile"]: entry["phishing_score"]
        for entry in manifest["stages"]["predict"]["predictions"]
    }
    assert manifest_scores == pytest.approx(summary_scores)


@pytest.mark.parametrize(
    ("mutate", "expected_fragment"),
    [
        (lambda frame: frame.drop(columns=["UsingIP"]), "UsingIP"),
        (lambda frame: frame.assign(LongURL=2), "LongURL"),
        (lambda frame: frame.assign(Extra=1), "Extra"),
        (lambda frame: frame.assign(**{TARGET_COLUMN: 0}), "class"),
        (lambda frame: frame.assign(HTTPS=float("nan")), "missing value"),
    ],
)
def test_predict_rejects_invalid_profile_input(
    tmp_path: Path,
    mutate,
    expected_fragment: str,
) -> None:
    config, artifacts_dir, profiles_path = prepare(tmp_path)
    frame = pd.read_csv(profiles_path)
    mutate(frame).to_csv(profiles_path, index=False)

    with pytest.raises(PredictError, match=expected_fragment):
        run_predict(config)

    assert not (artifacts_dir / PREDICTIONS_FILENAME).exists()
    assert not (artifacts_dir / SUMMARY_FILENAME).exists()


def test_predict_rejects_fewer_than_three_profiles(tmp_path: Path) -> None:
    config, artifacts_dir, _profiles_path = prepare(
        tmp_path, rows=default_profile_rows()[:2]
    )

    with pytest.raises(PredictError, match="minimal 3"):
        run_predict(config)

    assert not (artifacts_dir / PREDICTIONS_FILENAME).exists()
    assert not (artifacts_dir / SUMMARY_FILENAME).exists()


def test_validate_profile_frame_rejects_ambiguous_identifier() -> None:
    frame = pd.DataFrame(
        [profile_row("ISA", LEGIT_PROFILE, 1) | {"name": "ISA"}]
    )
    with pytest.raises(PredictError, match="ambigu"):
        validate_profile_frame(frame)


def test_predict_without_target_column(tmp_path: Path) -> None:
    config, _artifacts_dir, _profiles_path = prepare(
        tmp_path, include_class=False
    )
    result = run_predict(config)

    predictions = pd.read_csv(result.predictions_path)
    assert len(predictions) == 3
    assert predictions[TRUE_CLASS_COLUMN].isna().all()
    assert predictions[CORRECT_COLUMN].isna().all()
    assert result.summary["has_true_class"] is False
    assert "accuracy" not in result.summary
    assert all(
        entry["true_class"] is None and entry["correct"] is None
        for entry in result.summary["predictions"]
    )


def test_predict_never_reads_test_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, artifacts_dir, _profiles_path = prepare(
        tmp_path, test_content="bukan,csv,test\n1,2,3\n"
    )
    read_names: list[str] = []
    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        name = Path(path).name
        read_names.append(name)
        if name == "test.csv":
            raise AssertionError("tahap predict membaca artifacts/test.csv")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)

    result = run_predict(config)

    assert result.summary["test_read"] is False
    assert "test.csv" not in read_names
    assert read_names == ["profiles.csv"]
    assert sha256_file(tmp_path / "split" / "test" / "test.csv")


def test_predict_svm_score_is_unit_range_and_label_consistent(
    tmp_path: Path,
) -> None:
    config, artifacts_dir, _profiles_path = prepare(tmp_path)
    fit_tiny_svm_model(artifacts_dir / "model_selected.pkl")

    result = run_predict(config)

    predictions = pd.read_csv(result.predictions_path)
    assert predictions[PHISHING_SCORE_COLUMN].between(0.0, 1.0).all()
    assert "phishing" in result.summary["score_definition"].lower()
    summary_scores = {
        entry["profile"]: entry["phishing_score"]
        for entry in result.summary["predictions"]
    }
    for row in predictions.itertuples(index=False):
        assert summary_scores[row.profile] == pytest.approx(row.phishing_score)


def test_cli_predict_subcommand(tmp_path: Path) -> None:
    config, artifacts_dir, _profiles_path = prepare(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "phishing",
            "--config",
            str(config.source_path),
            "predict",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    stdout = completed.stdout.lower()
    assert "prediksi selesai" in stdout
    assert "3 baris" in stdout
    assert "skor" in stdout
    predictions = pd.read_csv(artifacts_dir / PREDICTIONS_FILENAME)
    for row in predictions.itertuples(index=False):
        assert row.profile in completed.stdout
        assert f"{row.phishing_score:.4f}" in completed.stdout
    assert (artifacts_dir / PREDICTIONS_FILENAME).is_file()
    assert (artifacts_dir / SUMMARY_FILENAME).is_file()
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert "predict" in manifest["stages"]


def test_repo_samples_profiles_csv_is_valid() -> None:
    path = ROOT / "samples" / "profiles.csv"
    assert path.is_file()

    frame = pd.read_csv(path)
    identifier = validate_profile_frame(frame)

    assert identifier == PROFILE_ID_COLUMN
    assert list(frame.columns) == [
        PROFILE_ID_COLUMN,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]
    assert len(frame) == 3
    assert set(frame[PROFILE_ID_COLUMN]) == {
        "Phising32Source",
        "ISA",
        "phishunt",
    }
    assert frame[PROFILE_ID_COLUMN].is_unique
    assert frame[list(FEATURE_COLUMNS)].isin([-1, 0, 1]).all().all()
    assert set(frame[TARGET_COLUMN]) <= {-1, 1}
