"""Penulisan dan pembacaan artefak tahap.

Semua tahap menulis hasil kerjanya ke ``artifacts_dir`` (default
``artifacts/``) dan tahap berikutnya membaca berkas yang sama. Fungsi di sini
sengaja kecil dan generik agar setiap tahap memakai konvensi yang sama:
tulis CSV/JSON, baca kembali, dan hitung sidik jari SHA-256.

Penulisan dilakukan secara atomik (berkas sementara lalu ``os.replace``) agar
run yang gagal di tengah tidak meninggalkan artefak setengah jadi.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd


def sha256_file(path: str | Path) -> str:
    """Hitung sidik jari SHA-256 dari isi berkas."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: str | Path, text: str) -> Path:
    """Tulis teks ke ``path`` lewat berkas sementara di direktori yang sama."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_json_artifact(path: str | Path, payload: Any) -> Path:
    """Tulis ``payload`` sebagai JSON terindentasi dan kembalikan path-nya."""
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return _atomic_write_text(path, text)


def read_json_artifact(path: str | Path) -> Any:
    """Baca artefak JSON."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_csv_artifact(path: str | Path, frame: pd.DataFrame) -> Path:
    """Tulis DataFrame sebagai CSV tanpa indeks, secara atomik."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        frame.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_csv_artifact(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Baca artefak CSV sebagai DataFrame."""
    return pd.read_csv(path, **kwargs)
