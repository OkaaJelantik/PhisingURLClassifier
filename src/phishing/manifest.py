"""Manifest run: catatan konfigurasi, seed, versi, dan sidik jari artefak.

Satu berkas ``artifacts/manifest.json`` mencatat seluruh tahap yang sudah
berjalan untuk run saat ini. Setiap tahap memperbarui entri tahapnya sendiri
tanpa menghapus entri tahap lain, sehingga orkestrasi ``run`` (tiket #18)
dapat mengumpulkan seluruh tahap dalam satu manifest.

Struktur manifest::

    {
      "manifest_version": 1,
      "version": "0.1.0",            # versi paket phishing
      "python": "3.12.16",
      "seed": 42,
      "config_path": "configs/train.toml",
      "config_sha256": "...",
      "config": { ...isi TOML... },
      "stages": {
        "preprocess": {
          "finished_at": "2026-...Z",
          "artifacts": [
            {"path": "preprocessed.csv", "sha256": "...", "bytes": 123}
          ]
        }
      }
    }
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import __version__
from .artifacts import read_json_artifact, sha256_file, write_json_artifact
from .config import Config

MANIFEST_FILENAME = "manifest.json"
MANIFEST_VERSION = 1


class ManifestError(ValueError):
    """Berkas manifest tidak bisa dibaca atau strukturnya tidak dikenali."""


def manifest_path(artifacts_dir: str | Path) -> Path:
    """Lokasi berkas manifest untuk direktori artefak tertentu."""
    return Path(artifacts_dir) / MANIFEST_FILENAME


def config_sha256(config: Config) -> str:
    """Sidik jari isi konfigurasi (tanpa bergantung pada lokasi berkas)."""
    canonical = json.dumps(
        config.raw, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_manifest(artifacts_dir: str | Path) -> dict[str, Any]:
    """Baca manifest yang ada, atau kembalikan manifest kosong."""
    path = manifest_path(artifacts_dir)
    if not path.is_file():
        return {"manifest_version": MANIFEST_VERSION, "stages": {}}
    try:
        manifest = read_json_artifact(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Manifest '{path}' tidak bisa dibaca: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("stages"), dict
    ):
        raise ManifestError(f"Manifest '{path}' tidak memiliki struktur yang dikenali")
    return manifest


def _artifact_entry(artifacts_dir: Path, artifact: str | Path) -> dict[str, Any]:
    path = Path(artifact)
    try:
        relative = path.resolve().relative_to(artifacts_dir.resolve())
        name = relative.as_posix()
    except ValueError:
        name = str(path)
    return {
        "path": name,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _manifest_run_fields(config: Config) -> dict[str, Any]:
    """Identitas run yang sama untuk setiap manifest yang ditulis."""
    return {
        "manifest_version": MANIFEST_VERSION,
        "version": __version__,
        "python": platform.python_version(),
        "seed": config.seed,
        "config_path": str(config.source_path),
        "config_sha256": config_sha256(config),
        "config": config.raw,
    }


def start_manifest(
    artifacts_dir: str | Path, config: Config
) -> dict[str, Any]:
    """Mulai manifest baru untuk satu eksekusi ``run`` penuh.

    Manifest lama ditimpa secara atomik dengan manifest bersih yang hanya
    memuat identitas run dan ``stages`` kosong. Setiap tahap kemudian menambah
    entrinya lewat :func:`record_stage`. Tahap yang gagal tidak meninggalkan
    entri tahap lanjutan dari run sebelumnya.

    Args:
        artifacts_dir: direktori artefak tahap.
        config: konfigurasi run yang sudah divalidasi.

    Returns:
        Manifest bersih yang sudah ditulis ke disk.
    """
    manifest: dict[str, Any] = _manifest_run_fields(config)
    manifest["stages"] = {}
    write_json_artifact(manifest_path(artifacts_dir), manifest)
    return manifest


def record_stage(
    artifacts_dir: str | Path,
    *,
    stage: str,
    config: Config,
    artifact_paths: Iterable[str | Path],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Catat satu tahap selesai beserta sidik jari artefaknya.

    Args:
        artifacts_dir: direktori artefak tahap.
        stage: nama tahap, misalnya ``"preprocess"``.
        config: konfigurasi run yang sudah divalidasi.
        artifact_paths: berkas yang dihasilkan tahap ini.
        extra: data tambahan khusus tahap (misalnya ringkasan).

    Returns:
        Manifest lengkap yang sudah ditulis ke disk.
    """
    artifacts_dir = Path(artifacts_dir)
    manifest = load_manifest(artifacts_dir)
    manifest.update(_manifest_run_fields(config))

    stage_entry: dict[str, Any] = {
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifacts": [
            _artifact_entry(artifacts_dir, artifact) for artifact in artifact_paths
        ],
    }
    if extra:
        stage_entry.update(extra)
    manifest.setdefault("stages", {})[stage] = stage_entry

    write_json_artifact(manifest_path(artifacts_dir), manifest)
    return manifest
