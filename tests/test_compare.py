"""Tes e2e subcommand ``compare`` multi-seed (tiket #25).

Fixture kecil hermetic: data mentah sintetis, grid tuning minimal, dan
``cv_folds=2``. Tes memeriksa perilaku eksternal: berkas artefak, riwayat run,
keluaran CLI, dan kode keluar.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import make_clean_frame, write_config

from phishing.artifacts import read_json_artifact
from phishing.config import load_config
from phishing.evaluate import METRICS_FILENAME
from phishing.history import read_run_entries
from phishing.run import SelfCheckError, run_self_check

ROOT = Path(__file__).resolve().parents[1]
COMPARE_STAGES = ("preprocess", "split", "train", "evaluate")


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


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
    """Siapkan dataset mini dan konfigurasi; kembalikan (config_path, artifacts_dir)."""
    raw = make_clean_frame(120, 60)
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_path,
        artifacts_dir=artifacts_dir,
        output_dir=tmp_path / "output",
        samples_csv=tmp_path / "profiles.csv",
    )
    text = config_path.read_text(encoding="utf-8").replace(
        "cv_folds = 5", "cv_folds = 2"
    )
    config_path.write_text(text, encoding="utf-8")
    return config_path, artifacts_dir


def test_compare_cli_runs_each_seed_prints_table_and_writes_summary(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)
    seeds = [42, 7, 13]

    completed = run_cli(
        [
            "compare",
            "--config",
            str(config_path),
            "--seeds",
            ",".join(str(seed) for seed in seeds),
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0, completed.stderr
    stdout = completed.stdout
    assert "prediksi tidak dijalankan" in stdout.lower()
    assert "self-check lulus" in stdout.lower()

    # Setiap seed menambah tepat satu entri riwayat, sesuai urutan eksekusi.
    runs = read_run_entries(artifacts_dir)
    assert [entry["seed"] for entry in runs] == seeds
    assert len({entry["run_id"] for entry in runs}) == len(seeds)

    summary_path = artifacts_dir / "compare_summary.json"
    assert summary_path.is_file()
    summary = read_json_artifact(summary_path)
    assert summary["seeds"] == seeds
    assert summary["delta_definition"] == "current - previous"
    entries = summary["entries"]
    assert len(entries) == len(seeds)

    for index, (row, history) in enumerate(zip(entries, runs)):
        assert row["run_id"] == history["run_id"]
        assert row["seed"] == history["seed"] == seeds[index]
        assert row["selected_model"] == history["selected_model"]
        assert row["metrics"] == history["metrics"]
        assert row["acceptance_passed"] == history["acceptance_passed"]
        if index == 0:
            assert row["deltas"] is None
        else:
            previous = runs[index - 1]["metrics"]
            assert set(row["deltas"]) == set(history["metrics"])
            for key, value in row["deltas"].items():
                assert value == pytest.approx(
                    history["metrics"][key] - previous[key]
                )

    # Angka tabel CLI cocok dengan ringkasan JSON dan riwayat.
    for history in runs:
        assert history["run_id"] in stdout
        assert f"{history['metrics']['accuracy']:.4f}" in stdout
        assert f"{history['metrics']['f1_phishing']:.4f}" in stdout
        assert f"{history['metrics']['roc_auc']:.4f}" in stdout
        assert f"{history['metrics']['average_precision']:.4f}" in stdout
    for index in range(1, len(seeds)):
        deltas = entries[index]["deltas"]
        for key in (
            "accuracy",
            "f1_phishing",
            "roc_auc",
            "average_precision",
        ):
            assert f"{deltas[key]:+.4f}" in stdout
        for key in ("fn", "fp"):
            assert f"{deltas[key]:+d}" in stdout

    # Artefak tahap akhir konsisten dengan seed terakhir; prediksi tidak dibuat.
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert tuple(manifest["stages"]) == COMPARE_STAGES
    assert "predict" not in manifest["stages"]
    assert manifest["seed"] == seeds[-1]
    assert manifest["config"]["seed"] == seeds[-1]
    assert manifest["stages"]["split"]["seed"] == seeds[-1]
    assert manifest["stages"]["train"]["seed"] == seeds[-1]
    assert manifest["stages"]["evaluate"]["seed"] == seeds[-1]

    split_summary = read_json_artifact(artifacts_dir / "split_summary.json")
    train_summary = read_json_artifact(artifacts_dir / "train_summary.json")
    metrics = read_json_artifact(artifacts_dir / METRICS_FILENAME)
    last = runs[-1]["metrics"]
    assert split_summary["seed"] == seeds[-1]
    assert train_summary["seed"] == seeds[-1]
    assert metrics["test"]["accuracy"] == pytest.approx(last["accuracy"])
    assert metrics["test"]["f1"]["-1"] == pytest.approx(last["f1_phishing"])
    assert metrics["roc_auc"]["selected"] == pytest.approx(last["roc_auc"])
    assert metrics["average_precision"]["selected"] == pytest.approx(
        last["average_precision"]
    )
    assert not (artifacts_dir / "predictions.csv").exists()
    assert not (artifacts_dir / "predict_summary.json").exists()


def test_compare_defaults_to_config_seed_when_seeds_omitted(
    tmp_path: Path,
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)

    completed = run_cli(
        ["compare", "--config", str(config_path)], cwd=tmp_path
    )

    assert completed.returncode == 0, completed.stderr
    runs = read_run_entries(artifacts_dir)
    assert len(runs) == 1
    assert runs[0]["seed"] == 42
    summary = read_json_artifact(artifacts_dir / "compare_summary.json")
    assert summary["seeds"] == [42]
    assert len(summary["entries"]) == 1
    assert summary["entries"][0]["deltas"] is None
    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert tuple(manifest["stages"]) == COMPARE_STAGES
    assert manifest["seed"] == 42


@pytest.mark.parametrize("bad_seeds", ["", "abc", "42,,7", "42,abc"])
def test_compare_rejects_invalid_seeds_without_writing_artifacts(
    tmp_path: Path, bad_seeds: str
) -> None:
    config_path, artifacts_dir = _prepare(tmp_path)

    completed = run_cli(
        [
            "compare",
            "--config",
            str(config_path),
            "--seeds",
            bad_seeds,
        ],
        cwd=tmp_path,
    )

    assert completed.returncode != 0
    assert "seed" in completed.stderr.lower()
    assert not (artifacts_dir / "manifest.json").exists()


def test_compare_self_check_passes_for_four_stages_and_requires_last_seed(
    tmp_path: Path,
) -> None:
    from phishing.compare import run_compare

    config_path, artifacts_dir = _prepare(tmp_path)
    config = load_config(config_path)

    result = run_compare(config, seeds=[42, 7])

    assert result.self_check["passed"] is True
    assert result.self_check["passed_count"] == result.self_check["total_count"]
    assert result.manifest["seed"] == 7
    assert result.summary_path == artifacts_dir / "compare_summary.json"
    assert not (artifacts_dir / "predictions.csv").exists()

    final_config = replace(
        config, seed=7, raw={**config.raw, "seed": 7}
    )
    report = run_self_check(final_config, include_predict=False)
    assert report["passed"] is True
    # Self-check penuh tetap menuntut tahap predict.
    with pytest.raises(SelfCheckError):
        run_self_check(final_config)
