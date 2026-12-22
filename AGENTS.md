# PROJECT OVERVIEW
1. Mata Kuliah Kecerdasan Tiruan, mahasiswa semester 3, 2nd year.
2. Klasifikasi biner: Phishing (`-1`) vs Legitimate (`1`).
3. Data: Kaggle, kredibel; `dataset/phishing.csv` dan `regresi3.py` read-only.

# SINGLE SOURCE OF TRUTH
1. Tema: Klasifikasi URL Phishing Menggunakan Algoritma Random Forest Classifier Berdasarkan Karakteristik Fitur Web.
2. `PRD.md` — spesifikasi, success criteria, guardrail, checkpoint.

# KONTEKS ON-DEMAND
Baca hanya saat butuh; jangan brute force baca seluruh codebase:
- `.archify/architecture-regresi-codebase-20261221-133000/candidate.json` — graph arsitektur codebase (14 komponen, 25 koneksi, 2 region guardrail, 3 card); `codebase.html` untuk tampilan visual. Folder `.archify/` adalah artefak lokal yang di-ignore; regenerate dengan archify bila belum ada.
- `context/project.md` — ringkasan tugas, data, pipeline, hasil, guardrail.
- `context/laporan-docs/` — referensi tugas laporan.

Laporan adalah out of scope sesi development. Jangan kerjakan laporan kecuali user eksplisit minta sesi laporan; untuk itu baca `context/laporan-docs/` dulu.

Aturan graph:
- Pakai graph sebagai pintu masuk saat menjelajah kode; buka file sumber hanya untuk detail yang tidak ada di graph.
- Jika graph tidak cocok dengan kode, catat dan perbarui.
- Jika perubahan kode berarti (komponen/relasi/alur/guardrail berubah): update `candidate.json`, jalankan ulang `finalize` dengan `--repo-root /home/lann/Projects/regresi`, lalu perbarui commit basis di sini. Jangan edit HTML manual.

## Agent skills

### Issue tracker

GitHub Issues in `OkaaJelantik/regresi`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` at the repo root, with architecture decisions in `docs/adr/`. See `docs/agents/domain.md`.
