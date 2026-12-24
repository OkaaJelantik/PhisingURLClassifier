"""Tes e2e orkestrasi ``python -m phishing run`` + self-check.

Fixture kecil memakai data mentah sintetis dengan pola fitur unik agar
preprocess -> split -> train -> evaluate -> predict berjalan hermetik dengan
grid tuning minimal dan ``cv_folds=2``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from conftest import make_clean_frame, write_config

from phishing.artifacts import read_json_artifact, sha256_file
from phishing.config import load_config
from phishing.preprocess import FEATURE_COLUMNS, TARGET_COLUMN
from phishing.run import (
    EVALUATE_PLOTS,
    REQUIRED_ARTIFACTS,
    STAGE_ORDER,
    SelfCheckError,
    run_self_check,
)

ROOT = Path(__file__).resolve().parents[1]


def run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"
    return subprocess.run(
        [sys.executable, "-m", "phishing", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _write_small_config(path: Path, *, raw_data: Path, artifacts_dir: Path) -> Path:
    config_path = write_config(
        path,
        raw_data=raw_data,
        artifacts_dir=artifacts_dir,
        output_dir=path.parent / "output",
        samples_csv=path.parent / "profiles.csv",
    )
    text = config_path.read_text(encoding="utf-8").replace(
        "cv_folds = 5", "cv_folds = 2"
    )
    config_path.write_text(text, encoding="utf-8")
    return config_path


def _write_profiles(path: Path) -> Path:
    """Tiga profil sampel dengan pola fitur berbeda dan kelas acuan."""
    patterns = {
        "Phising32Source": ([-1] * len(FEATURE_COLUMNS), -1),
        "ISA": ([1] * len(FEATURE_COLUMNS), 1),
        "phishunt": ([0] * len(FEATURE_COLUMNS), -1),
    }
    rows: list[dict[str, object]] = []
    for name, (values, label) in patterns.items():
        row: dict[str, object] = {"profile": name}
        row.update(dict(zip(FEATURE_COLUMNS, values)))
        row[TARGET_COLUMN] = label
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return path


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
    """Siapkan dataset mini, profil sampel, dan konfigurasi; kembalikan
    (config_path, artifacts_dir)."""
    raw = make_clean_frame(120, 60)
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    _write_profiles(tmp_path / "profiles.csv")
    artifacts_dir = tmp_path / "artifacts"
    config_path = _write_small_config(
        tmp_path / "train.toml", raw_data=raw_path, artifacts_dir=artifacts_dir
    )
    return config_path, artifacts_dir


def test_run_e2e_from_fresh_state_forms_all_artifacts_and_manifest(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    assert not artifacts_dir.exists()

    completed = run_cli(
        ["run", "--config", str(config_path)], cwd=tmp_path
    )

    assert completed.returncode == 0, completed.stderr
    stdout = completed.stdout.lower()
    assert "run end-to-end selesai" in stdout
    assert "self-check lulus" in stdout
    assert "acceptance" in stdout
    assert "tahap 1/5" in stdout and "tahap 5/5" in stdout

    manifest_path = artifacts_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = read_json_artifact(manifest_path)
    assert tuple(manifest["stages"]) == STAGE_ORDER
    assert manifest["seed"] == 42
    assert manifest["version"] == "0.1.0"
    assert manifest["config"]["seed"] == 42
    assert manifest["config_sha256"]

    for stage, names in REQUIRED_ARTIFACTS.items():
        entry = manifest["stages"][stage]
        assert entry["finished_at"]
        fingerprints = {
            artifact["path"]: artifact["sha256"]
            for artifact in entry["artifacts"]
        }
        for name in names:
            path = artifacts_dir / name
            if stage == "preprocess" and name == "preprocessed.csv":
                path = tmp_path / name
                recorded = str(path)
            elif stage == "split" and name in (
                "train.csv",
                "validation.csv",
                "test.csv",
            ):
                subdir = {
                    "train.csv": "train",
                    "validation.csv": "validation",
                    "test.csv": "test",
                }[name]
                path = tmp_path / "split" / subdir / name
                recorded = str(path)
            else:
                recorded = name
            assert path.is_file(), f"artefak {stage}/{name} hilang"
            assert fingerprints[recorded] == sha256_file(path)
        if stage == "evaluate":
            for name in EVALUATE_PLOTS:
                plot = tmp_path / "output" / name
                assert plot.is_file()
                assert sha256_file(plot) in fingerprints.values()

    metrics = read_json_artifact(artifacts_dir / "evaluate_metrics.json")
    assert metrics["test_read"] is True
    for key in ("accuracy", "precision", "recall", "f1", "macro"):
        assert key in metrics["test"]
    assert set(metrics["test"]["f1"]) >= {"-1", "1"}
    assert metrics["test"]["confusion_matrix"]["labels"] == [-1, 1]
    for key in (
        "cv",
        "roc_auc",
        "average_precision",
        "mcnemar",
        "feature_importance",
        "acceptance",
    ):
        assert key in metrics
    assert manifest["stages"]["evaluate"][
        "average_precision_phishing"
    ] == pytest.approx(metrics["average_precision"]["selected"])
    acceptance = metrics["acceptance"]
    assert acceptance["config"] == {
        "min_accuracy": 0.90,
        "min_f1_phishing": 0.95,
    }
    assert acceptance["passed"] is all(
        item["pass"] for item in acceptance["criteria"].values()
    )

    train_summary = read_json_artifact(artifacts_dir / "train_summary.json")
    assert train_summary["test_read"] is False
    assert manifest["stages"]["train"]["test_read"] is False
    assert manifest["stages"]["evaluate"]["test_read"] is True

    predictions = pd.read_csv(artifacts_dir / "predictions.csv")
    assert len(predictions) == 3
    assert set(predictions["profile"]) == {"Phising32Source", "ISA", "phishunt"}
    assert set(predictions["predicted_code"]) <= {-1, 1}
    assert "phishing_score" in predictions.columns
    assert predictions["phishing_score"].between(0.0, 1.0).all()
    summarize = read_json_artifact(artifacts_dir / "predict_summary.json")
    summary_scores = {
        entry["profile"]: entry["phishing_score"]
        for entry in summarize["predictions"]
    }
    for row in predictions.itertuples(index=False):
        assert summary_scores[row.profile] == pytest.approx(row.phishing_score)
    assert manifest["stages"]["predict"]["rows"] == 3

    # Self-check lulus saat dijalankan ulang pada artefak yang sama.
    config = load_config(config_path)
    report = run_self_check(config)
    assert report["passed"] is True
    assert report["passed_count"] == report["total_count"]


def test_run_stops_on_stage_failure_with_nonzero_exit_and_no_downstream_stages(
    tmp_path: Path,
) -> None:
    raw = make_clean_frame(120, 60)
    raw.loc[0, "UsingIP"] = 5
    raw_path = tmp_path / "bad.csv"
    raw.to_csv(raw_path, index=False)
    _write_profiles(tmp_path / "profiles.csv")
    artifacts_dir = tmp_path / "artifacts"
    config_path = _write_small_config(
        tmp_path / "train.toml", raw_data=raw_path, artifacts_dir=artifacts_dir
    )

    completed = run_cli(
        ["run", "--config", str(config_path)], cwd=tmp_path
    )

    assert completed.returncode != 0
    assert "UsingIP" in completed.stderr
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert "split" not in manifest["stages"]
    assert "train" not in manifest["stages"]
    assert "evaluate" not in manifest["stages"]
    assert "predict" not in manifest["stages"]
    for name in ("train.csv", "validation.csv", "test.csv"):
        assert not (tmp_path / "split").exists()
    assert not (artifacts_dir / "predictions.csv").exists()
    assert not (tmp_path / "preprocessed.csv").exists()


def test_run_failure_preserves_previous_manifest(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    first = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    first_manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert tuple(first_manifest["stages"]) == STAGE_ORDER

    # Rusak data mentah sehingga run berikutnya gagal di preprocessing.
    raw_path = tmp_path / "raw.csv"
    broken = pd.read_csv(raw_path)
    broken.loc[0, "UsingIP"] = 5
    broken.to_csv(raw_path, index=False)

    second = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)

    assert second.returncode != 0
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    # Run gagal tidak boleh menghapus manifest run sukses sebelumnya.
    assert manifest == first_manifest
    assert tuple(manifest["stages"]) == STAGE_ORDER
    assert manifest["seed"] == 42


def test_rerun_same_config_rewrites_manifest_and_keeps_artifacts_valid(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    first = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    first_manifest = read_json_artifact(artifacts_dir / "manifest.json")
    first_predictions = sha256_file(artifacts_dir / "predictions.csv")
    first_test = sha256_file(tmp_path / "split" / "test" / "test.csv")

    time.sleep(1.1)
    second = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)

    assert second.returncode == 0, second.stderr
    second_manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert tuple(second_manifest["stages"]) == STAGE_ORDER
    assert second_manifest["config_sha256"] == first_manifest["config_sha256"]
    assert second_manifest["seed"] == first_manifest["seed"]
    for stage in STAGE_ORDER:
        assert (
            second_manifest["stages"][stage]["finished_at"]
            >= first_manifest["stages"][stage]["finished_at"]
        )
    assert (
        second_manifest["stages"]["preprocess"]["finished_at"]
        != first_manifest["stages"]["preprocess"]["finished_at"]
    )
    # Artefak deterministik dengan seed sama; seluruh sidik jari tetap cocok.
    assert sha256_file(artifacts_dir / "predictions.csv") == first_predictions
    assert sha256_file(tmp_path / "split" / "test" / "test.csv") == first_test
    for stage, entry in second_manifest["stages"].items():
        for artifact in entry["artifacts"]:
            path = Path(artifact["path"])
            if not path.is_absolute():
                path = artifacts_dir / path
            if not path.is_file():
                path = tmp_path / path
            assert path.is_file(), f"{stage}: {artifact['path']} hilang"
            assert sha256_file(path) == artifact["sha256"]

    config = load_config(config_path)
    assert run_self_check(config)["passed"] is True


def test_self_check_detects_tampered_artifact(tmp_path: Path) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    config = load_config(config_path)

    # Ubah isi artefak tanpa memperbarui manifest -> sha256 tidak cocok.
    (tmp_path / "preprocessed.csv").write_text(
        "UsingIP,class\n1,-1\n", encoding="utf-8"
    )
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "sha256" in str(excinfo.value)


def test_self_check_detects_missing_or_inconsistent_average_precision(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    config = load_config(config_path)
    metrics_path = artifacts_dir / "evaluate_metrics.json"
    manifest_path = artifacts_dir / "manifest.json"
    original_metrics = metrics_path.read_text(encoding="utf-8")
    original_manifest = manifest_path.read_text(encoding="utf-8")

    def rewrite_metrics(metrics: dict) -> None:
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        manifest = json.loads(original_manifest)
        for artifact in manifest["stages"]["evaluate"]["artifacts"]:
            if artifact["path"] == "evaluate_metrics.json":
                artifact["sha256"] = sha256_file(metrics_path)
                artifact["bytes"] = metrics_path.stat().st_size
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    metrics = json.loads(original_metrics)
    del metrics["average_precision"]
    rewrite_metrics(metrics)
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "average_precision" in str(excinfo.value)

    metrics = json.loads(original_metrics)
    metrics["average_precision"]["selected"] = 0.123
    rewrite_metrics(metrics)
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "average_precision" in str(excinfo.value)


def test_self_check_detects_missing_or_invalid_phishing_score(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    config = load_config(config_path)
    predictions_path = artifacts_dir / "predictions.csv"
    manifest_path = artifacts_dir / "manifest.json"
    original_predictions = predictions_path.read_text(encoding="utf-8")
    original_manifest = manifest_path.read_text(encoding="utf-8")

    def rewrite_predictions(frame: pd.DataFrame) -> None:
        frame.to_csv(predictions_path, index=False)
        manifest = json.loads(original_manifest)
        for artifact in manifest["stages"]["predict"]["artifacts"]:
            if artifact["path"] == "predictions.csv":
                artifact["sha256"] = sha256_file(predictions_path)
                artifact["bytes"] = predictions_path.stat().st_size
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    frame = pd.read_csv(predictions_path)
    rewrite_predictions(frame.drop(columns=["phishing_score"]))
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "phishing_score" in str(excinfo.value)

    frame = pd.read_csv(predictions_path)
    frame["phishing_score"] = 1.5
    rewrite_predictions(frame)
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "phishing_score" in str(excinfo.value)


def test_self_check_detects_missing_stage_and_missing_prediction(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    config = load_config(config_path)

    (artifacts_dir / "predictions.csv").unlink()
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "predict" in str(excinfo.value)


def test_self_check_detects_missing_or_inconsistent_acceptance(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    config = load_config(config_path)
    metrics_path = artifacts_dir / "evaluate_metrics.json"
    manifest_path = artifacts_dir / "manifest.json"
    original_metrics = metrics_path.read_text(encoding="utf-8")
    original_manifest = manifest_path.read_text(encoding="utf-8")

    def rewrite_metrics(metrics: dict) -> None:
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        manifest = json.loads(original_manifest)
        for artifact in manifest["stages"]["evaluate"]["artifacts"]:
            if artifact["path"] == "evaluate_metrics.json":
                artifact["sha256"] = sha256_file(metrics_path)
                artifact["bytes"] = metrics_path.stat().st_size
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    metrics = json.loads(original_metrics)
    del metrics["acceptance"]
    rewrite_metrics(metrics)
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "acceptance" in str(excinfo.value)

    tamperings = [
        lambda block: block["criteria"]["accuracy"].__setitem__("target", 0.5),
        lambda block: block["criteria"]["f1_phishing"].__setitem__(
            "achieved", 0.123
        ),
        lambda block: block["criteria"]["accuracy"].__setitem__("pass", False),
        lambda block: block.__setitem__("passed", not block["passed"]),
    ]
    for tamper in tamperings:
        metrics = json.loads(original_metrics)
        tamper(metrics["acceptance"])
        rewrite_metrics(metrics)
        with pytest.raises(SelfCheckError) as excinfo:
            run_self_check(config)
        assert "acceptance" in str(excinfo.value)


def test_failing_acceptance_does_not_fail_run_or_self_check(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        .replace("max_depth = [2]", "max_depth = [1]")
        .replace("gamma = [0.01]", "gamma = [1e-9]")
        + "\n[acceptance]\nmin_accuracy = 1.0\nmin_f1_phishing = 1.0\n",
        encoding="utf-8",
    )
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert "self-check lulus" in completed.stdout.lower()
    metrics = read_json_artifact(artifacts_dir / "evaluate_metrics.json")
    acceptance = metrics["acceptance"]
    assert acceptance["config"] == {
        "min_accuracy": 1.0,
        "min_f1_phishing": 1.0,
    }
    assert acceptance["passed"] is False
    assert acceptance["failed_criteria"]
    config = load_config(config_path)
    report = run_self_check(config)
    assert report["passed"] is True


def test_run_appends_history_and_summary_reports_entry_count(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)

    first = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    assert "riwayat" in first.stdout.lower()
    assert "1 entri" in first.stdout
    runs_path = artifacts_dir / "runs.jsonl"
    assert runs_path.is_file()
    first_bytes = runs_path.read_bytes()
    first_lines = first_bytes.decode("utf-8").splitlines()
    assert len(first_lines) == 1
    first_entry = json.loads(first_lines[0])
    assert first_entry["metrics"]["average_precision"] == pytest.approx(
        read_json_artifact(artifacts_dir / "evaluate_metrics.json")[
            "average_precision"
        ]["selected"]
    )
    assert "acceptance" in first_entry and "passed" in first_entry["acceptance"]

    second = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert second.returncode == 0, second.stderr
    assert "2 entri" in second.stdout
    assert runs_path.read_bytes().startswith(first_bytes)
    second_lines = runs_path.read_text(encoding="utf-8").splitlines()
    assert len(second_lines) == 2
    second_entry = json.loads(second_lines[1])
    assert second_entry["run_id"] != first_entry["run_id"]


def test_self_check_detects_missing_or_mismatched_latest_history(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    completed = run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    config = load_config(config_path)
    runs_path = artifacts_dir / "runs.jsonl"
    original = runs_path.read_text(encoding="utf-8")

    # Riwayat hilang seluruhnya.
    runs_path.unlink()
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "riwayat" in str(excinfo.value).lower()

    # Baris terbaru hilang (berkas kosong).
    runs_path.write_text("", encoding="utf-8")
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "riwayat" in str(excinfo.value).lower()

    # Entri terbaru tidak cocok dengan artefak evaluasi (AP diubah).
    entry = json.loads(original.splitlines()[-1])
    entry["metrics"]["average_precision"] = 0.123
    runs_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(SelfCheckError) as excinfo:
        run_self_check(config)
    assert "riwayat" in str(excinfo.value).lower()

    runs_path.write_text(original, encoding="utf-8")
    assert run_self_check(config)["passed"] is True
