"""Tes e2e CLI ``python -m phishing preprocess`` dengan fixture kecil."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from phishing.artifacts import read_json_artifact, sha256_file
from conftest import write_config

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

    clean_path = artifacts_dir / "preprocessed.csv"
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
    assert entries["preprocessed.csv"] == sha256_file(clean_path)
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
    assert (artifacts_dir / "preprocessed.csv").is_file()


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
    assert not (artifacts_dir / "preprocessed.csv").exists()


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
