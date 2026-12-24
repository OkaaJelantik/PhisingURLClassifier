"""Riwayat run append-only di ``artifacts/runs.jsonl``.

Setiap evaluasi menambahkan tepat satu baris JSON (JSON Lines) berisi identitas
run, konfigurasi, metrik test, dan status penerimaan. Baris lama tidak pernah
diubah: berkas hanya dibuka dalam mode append, sehingga riwayat tetap utuh
ketika artefak ``evaluate_metrics.json`` dan ``manifest.json`` ditimpa run
berikutnya.

Entri dibangun dari artefak evaluasi (``evaluate_metrics.json``) dan manifest
run (``manifest.json``) sehingga dapat direkonstruksi kapan pun. Run id
memuat timestamp selesai (UTC) dan seed; bila kombinasi yang sama sudah ada
(misalnya dua evaluasi pada detik yang sama dengan seed yang sama), akhiran
``-2``, ``-3``, ... ditambahkan agar setiap run id unik.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

RUNS_FILENAME = "runs.jsonl"
RUN_SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
RUN_METRIC_KEYS: tuple[str, ...] = (
    "accuracy",
    "precision_phishing",
    "recall_phishing",
    "f1_phishing",
    "f1_macro",
    "roc_auc",
    "average_precision",
    "tp",
    "fn",
    "fp",
    "tn",
)


class HistoryError(ValueError):
    """Berkas riwayat run rusak atau entri tidak dapat dibangun."""


def runs_path(artifacts_dir: str | Path) -> Path:
    """Lokasi berkas riwayat run untuk direktori artefak tertentu."""
    return Path(artifacts_dir) / RUNS_FILENAME


def read_run_entries(artifacts_dir: str | Path) -> list[dict[str, Any]]:
    """Baca semua entri riwayat run sesuai urutan baris.

    Berkas yang belum ada dianggap riwayat kosong. Baris kosong diabaikan;
    baris yang bukan objek JSON yang valid melempar :class:`HistoryError`.
    """
    path = runs_path(artifacts_dir)
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HistoryError(
                    f"Baris {line_number} riwayat run bukan JSON yang valid: {exc}"
                ) from exc
            if not isinstance(entry, dict):
                raise HistoryError(
                    f"Baris {line_number} riwayat run bukan objek JSON."
                )
            entries.append(entry)
    return entries


def _compact_timestamp(finished_at: str) -> str:
    """Ubah timestamp ISO menjadi bentuk ringkas UTC ``YYYYMMDDTHHMMSSZ``."""
    try:
        moment = datetime.fromisoformat(finished_at)
    except (TypeError, ValueError) as exc:
        raise HistoryError(
            f"finished_at riwayat run tidak valid: {finished_at!r}"
        ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_run_id(
    finished_at: str,
    seed: int,
    existing_run_ids: Iterable[str] = (),
) -> str:
    """Buat run id unik dari timestamp selesai dan seed.

    Format dasar: ``<timestamp>-seed<seed>``. Bila id sudah dipakai, akhiran
    ``-2``, ``-3``, ... ditambahkan sampai unik.
    """
    existing = set(existing_run_ids)
    base = f"{_compact_timestamp(finished_at)}-seed{int(seed)}"
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HistoryError(f"{label} tidak ada atau bukan objek JSON.")
    return value


def build_run_entry(
    metrics: dict[str, Any],
    manifest: dict[str, Any],
    *,
    run_id: str | None = None,
    existing_run_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Bangun entri riwayat dari artefak metrik evaluasi dan manifest run."""
    metrics = _require_dict(metrics, "Metrik evaluasi")
    manifest = _require_dict(manifest, "Manifest run")
    stages = _require_dict(manifest.get("stages"), "Manifest stages")
    evaluate_stage = _require_dict(
        stages.get("evaluate"), "Entri tahap evaluate di manifest"
    )

    finished_at = evaluate_stage.get("finished_at")
    if not isinstance(finished_at, str) or not finished_at:
        raise HistoryError("Manifest evaluate tidak memuat finished_at.")

    seed = manifest.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise HistoryError(f"Seed manifest tidak valid: {seed!r}")

    config_block = _require_dict(manifest.get("config"), "Config manifest")
    split_block = _require_dict(
        config_block.get("split"), "Config split manifest"
    )
    split: dict[str, float] = {}
    for name in RUN_SPLIT_NAMES:
        value = split_block.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise HistoryError(f"Rasio split '{name}' tidak valid: {value!r}")
        split[name] = float(value)

    selected_model = metrics.get("selected_model")
    if not isinstance(selected_model, str) or not selected_model:
        raise HistoryError("Metrik evaluasi tidak memuat selected_model.")

    hyperparameters = metrics.get("selected_hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        raise HistoryError("selected_hyperparameters harus berupa objek JSON.")

    config_hash = manifest.get("config_sha256")
    if not isinstance(config_hash, str) or not config_hash:
        raise HistoryError("Manifest tidak memuat config_sha256.")

    rows_block = _require_dict(metrics.get("rows"), "Metrik rows")
    test_rows = rows_block.get("test")
    if not isinstance(test_rows, int) or isinstance(test_rows, bool):
        raise HistoryError(f"Jumlah baris test tidak valid: {test_rows!r}")

    test_block = _require_dict(metrics.get("test"), "Metrik test")
    confusion = _require_dict(
        test_block.get("confusion_matrix"), "Confusion matrix evaluasi"
    )
    roc_auc_block = _require_dict(metrics.get("roc_auc"), "Blok roc_auc")
    average_precision_block = _require_dict(
        metrics.get("average_precision"), "Blok average_precision"
    )
    acceptance = _require_dict(
        metrics.get("acceptance"), "Blok acceptance evaluasi"
    )
    try:
        test_metrics = {
            "accuracy": float(test_block["accuracy"]),
            "precision_phishing": float(test_block["precision"]["-1"]),
            "recall_phishing": float(test_block["recall"]["-1"]),
            "f1_phishing": float(test_block["f1"]["-1"]),
            "f1_macro": float(test_block["macro"]["f1"]),
            "roc_auc": float(roc_auc_block["selected"]),
            "average_precision": float(average_precision_block["selected"]),
            "tp": int(confusion["tp_phishing"]),
            "fn": int(confusion["fn_phishing"]),
            "fp": int(confusion["fp_phishing"]),
            "tn": int(confusion["tn_legitimate"]),
        }
        acceptance_block = {
            "passed": acceptance["passed"],
            "failed_criteria": acceptance["failed_criteria"],
            "criteria": acceptance["criteria"],
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise HistoryError(
            f"Metrik evaluasi tidak lengkap untuk entri riwayat: {exc}"
        ) from exc
    if not isinstance(acceptance_block["passed"], bool):
        raise HistoryError("acceptance.passed harus berupa boolean.")

    if run_id is None:
        resolved_run_id = make_run_id(
            finished_at, seed, existing_run_ids
        )
    else:
        if not isinstance(run_id, str) or not run_id:
            raise HistoryError("run_id harus berupa string tidak kosong.")
        resolved_run_id = run_id

    return {
        "run_id": resolved_run_id,
        "finished_at": finished_at,
        "seed": seed,
        "split": split,
        "selected_model": selected_model,
        "hyperparameters": hyperparameters,
        "config_sha256": config_hash,
        "test_rows": test_rows,
        "metrics": test_metrics,
        "acceptance": acceptance_block,
        "acceptance_passed": acceptance_block["passed"],
    }


def append_run_entry(
    artifacts_dir: str | Path, entry: dict[str, Any]
) -> Path:
    """Tambahkan satu entri sebagai satu baris JSON tanpa mengubah baris lama."""
    path = runs_path(artifacts_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    needs_newline = False
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            needs_newline = handle.read(1) != b"\n"
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        if needs_newline:
            # Baris lama tidak diubah; hanya memastikan entri baru mulai di
            # baris sendiri bila berkas lama berakhir tanpa newline.
            handle.write("\n")
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def record_run_entry(
    artifacts_dir: str | Path,
    metrics: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], int, Path]:
    """Bangun lalu append entri riwayat; kembalikan (entri, jumlah, path)."""
    entries = read_run_entries(artifacts_dir)
    existing_ids = [
        entry["run_id"]
        for entry in entries
        if isinstance(entry.get("run_id"), str)
    ]
    entry = build_run_entry(
        metrics, manifest, existing_run_ids=existing_ids
    )
    path = append_run_entry(artifacts_dir, entry)
    return entry, len(entries) + 1, path
