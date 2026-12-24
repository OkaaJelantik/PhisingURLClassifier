"""Tes e2e CLI ``python -m phishing preprocess`` dengan fixture kecil."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from phishing.artifacts import read_json_artifact, sha256_file
from phishing.preprocess import CLEAN_DATA_FILENAME
from conftest import make_clean_frame, write_config

ROOT = Path(__file__).resolve().parents[1]


def run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "phishing", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_preprocess_forms_artifacts_and_manifest(
    tmp_path: Path, raw_csv: Path
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=raw_csv, artifacts_dir=artifacts_dir
    )

    raw_hash = sha256_file(raw_csv)
    completed = run_cli(
        ["--config", str(config_path), "preprocess"], cwd=tmp_path
    )

    assert completed.returncode == 0, completed.stderr
    assert "preprocessing selesai" in completed.stdout.lower()

    clean_path = raw_csv.parent / "preprocessed.csv"
    summary_path = artifacts_dir / "preprocess_summary.json"
    manifest_path = artifacts_dir / "manifest.json"
    assert clean_path.is_file()
    assert summary_path.is_file()
    assert manifest_path.is_file()
    assert sha256_file(raw_csv) == raw_hash

    clean = pd.read_csv(clean_path)
    assert "Index" not in clean.columns
    assert len(clean) == 3

    summary = read_json_artifact(summary_path)
    assert summary["rows_raw"] == 10
    assert summary["rows_clean"] == 3
    assert summary["tie_patterns"] == 1

    manifest = read_json_artifact(manifest_path)
    assert manifest["seed"] == 42
    assert manifest["version"] == "0.1.0"
    assert manifest["config"]["seed"] == 42
    assert manifest["config_path"] == str(config_path)
    entries = {
        entry["path"]: entry["sha256"]
        for entry in manifest["stages"]["preprocess"]["artifacts"]
    }
    assert entries[str(clean_path)] == sha256_file(clean_path)
    assert entries["preprocess_summary.json"] == sha256_file(summary_path)


def test_cli_accepts_config_after_subcommand(tmp_path: Path, raw_csv: Path) -> None:
    artifacts_dir = tmp_path / "artifacts2"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=raw_csv, artifacts_dir=artifacts_dir
    )
    completed = run_cli(
        ["preprocess", "--config", str(config_path)], cwd=tmp_path
    )
    assert completed.returncode == 0, completed.stderr
    assert (raw_csv.parent / "preprocessed.csv").is_file()


def test_cli_rejects_invalid_schema_with_nonzero_exit(
    tmp_path: Path, raw_csv: Path
) -> None:
    bad = pd.read_csv(raw_csv)
    bad.loc[0, "UsingIP"] = 5
    bad_path = tmp_path / "bad.csv"
    bad.to_csv(bad_path, index=False)

    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=bad_path, artifacts_dir=artifacts_dir
    )
    completed = run_cli(
        ["--config", str(config_path), "preprocess"], cwd=tmp_path
    )

    assert completed.returncode != 0
    assert "UsingIP" in completed.stderr
    assert "domain fitur" in completed.stderr
    assert not (raw_csv.parent / "preprocessed.csv").exists()


def test_cli_rejects_invalid_config_with_nonzero_exit(
    tmp_path: Path, raw_csv: Path
) -> None:
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=raw_csv,
        artifacts_dir=tmp_path / "artifacts",
    )
    text = config_path.read_text(encoding="utf-8").replace("seed = 42\n", "")
    config_path.write_text(text, encoding="utf-8")

    completed = run_cli(
        ["--config", str(config_path), "preprocess"], cwd=tmp_path
    )
    assert completed.returncode != 0
    assert "seed" in completed.stderr


def test_cli_split_after_preprocess_forms_artifacts_and_manifest(
    tmp_path: Path,
) -> None:
    raw = make_clean_frame(120, 60)
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=raw_path, artifacts_dir=artifacts_dir
    )

    before = run_cli(["--config", str(config_path), "preprocess"], cwd=tmp_path)
    assert before.returncode == 0, before.stderr
    completed = run_cli(["--config", str(config_path), "split"], cwd=tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert "split selesai" in completed.stdout.lower()
    assert "test terkunci" in completed.stdout.lower()

    split_dir = raw_path.parent / "split"
    train_path = split_dir / "train" / "train.csv"
    validation_path = split_dir / "validation" / "validation.csv"
    test_path = split_dir / "test" / "test.csv"
    summary_path = artifacts_dir / "split_summary.json"
    for path in (train_path, validation_path, test_path, summary_path):
        assert path.is_file()

    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    test = pd.read_csv(test_path)
    assert len(train) == 126
    assert len(validation) == 27
    assert len(test) == 27

    features = [column for column in raw.columns if column != "class"]
    pattern_sets = [
        {tuple(row) for row in part[features].itertuples(index=False, name=None)}
        for part in (train, validation, test)
    ]
    assert pattern_sets[0].isdisjoint(pattern_sets[1])
    assert pattern_sets[0].isdisjoint(pattern_sets[2])
    assert pattern_sets[1].isdisjoint(pattern_sets[2])

    summary = read_json_artifact(summary_path)
    assert summary["seed"] == 42
    assert summary["ratios"] == {"train": 0.7, "validation": 0.15, "test": 0.15}

    manifest = read_json_artifact(artifacts_dir / "manifest.json")
    assert "preprocess" in manifest["stages"]
    assert "split" in manifest["stages"]
    split_stage = manifest["stages"]["split"]
    assert split_stage["seed"] == 42
    assert split_stage["ratios"] == {"train": 0.7, "validation": 0.15, "test": 0.15}
    fingerprints = {
        entry["path"]: entry["sha256"] for entry in split_stage["artifacts"]
    }
    for path, expected_sha in fingerprints.items():
        if not Path(path).is_absolute():
            path = artifacts_dir / path
        assert Path(path).is_file(), path
    assert fingerprints[str(train_path)] == sha256_file(train_path)
    assert fingerprints[str(validation_path)] == sha256_file(validation_path)
    assert fingerprints[str(test_path)] == sha256_file(test_path)
    assert fingerprints["split_summary.json"] == sha256_file(summary_path)


def test_cli_split_is_deterministic_across_runs(tmp_path: Path) -> None:
    raw = make_clean_frame(80, 40)
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    artifacts_dir = tmp_path / "artifacts"
    config_path = write_config(
        tmp_path / "train.toml", raw_data=raw_path, artifacts_dir=artifacts_dir
    )
    assert run_cli(
        ["--config", str(config_path), "preprocess"], cwd=tmp_path
    ).returncode == 0

    split_dir = raw_path.parent / "split"
    paths = {
        "train": split_dir / "train" / "train.csv",
        "validation": split_dir / "validation" / "validation.csv",
        "test": split_dir / "test" / "test.csv",
    }
    first = run_cli(["--config", str(config_path), "split"], cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    second = run_cli(["--config", str(config_path), "split"], cwd=tmp_path)
    assert second.returncode == 0, second.stderr
    assert {name: sha256_file(path) for name, path in paths.items()} == hashes


def test_cli_split_without_preprocess_fails_cleanly(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path / "train.toml",
        raw_data=tmp_path / "raw.csv",
        artifacts_dir=tmp_path / "artifacts",
    )
    completed = run_cli(["--config", str(config_path), "split"], cwd=tmp_path)

    assert completed.returncode != 0
    assert "preprocess" in completed.stderr.lower()
