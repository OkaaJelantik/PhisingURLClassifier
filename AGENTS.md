# PROJECT OVERVIEW
1. Mata Kuliah Kecerdasan Tiruan, mahasiswa semester 3, 2nd year.
2. Memilih proses Regresi: Prediksi atau Klasifikasi.
3. Data: Kaggle, Roboflow, etc. (Kredibel).

# PROJECT SPEC & STATUS
UNVERIFIED, Agent menerima codebase dari pekerjaan sebelumnya. Butuh audit dan guardrails kebutuhan tugas dari awal, bukan terima mentah progress saat ini.
- Terdapat beberapa PRD dan keputusan design yang sudah tersedia. Namun ingat, kita audit jujur bukan mengikuti mentah progressnya.
Singe Source of Truth:
1. Tema: Klasifikasi URL Phishing Menggunakan Algoritma Random Forest Classifier Berdasarkan Karakteristik Fitur Web
2. Design: User tidak punya bayangan jelas finalnya. perlu wayfinding atau upgrade state project saat ini sampai jelas dan sesuai requirement.

# KONTEKS ON-DEMAND
Baca hanya saat butuh, supaya tidak brute force baca seluruh codebase:
- `.archify/architecture-regresi-codebase-20261221-133000/candidate.json` — source otoritatif diagram arsitektur codebase (10 komponen, 11 koneksi, 2 region guardrail, 3 card); `codebase.html` untuk tampilan visual. Basis commit `9028c814` (commit 2026-11-27).
- `context/project.md` — ringkasan tugas, data, pipeline, hasil, guardrail.
- `PRD.md` — spesifikasi lengkap dan success criteria.
- `context/laporan-docs/` — referensi khusus tugas laporan (out of scope sesi development): spesifikasi, outline, dan isi laporan.

Laporan adalah out of scope sesi development. Jangan kerjakan laporan kecuali user eksplisit minta sesi laporan. Untuk sesi laporan, baca `context/laporan-docs/` dulu.

Aturan graph:
- Pakai graph sebagai pintu masuk saat menjelajah kode; buka file sumber hanya untuk detail yang tidak ada di graph.
- Jika graph tidak cocok dengan kode, catat dan perbarui.
- Setiap perubahan berarti pada kode (komponen/relasi/alur/guardrail berubah): update `candidate.json`, jalankan ulang `finalize` dengan `--repo-root /home/lann/Projects/regresi`, lalu perbarui commit basis di sini. Jangan edit HTML manual.

## Agent skills

### Issue tracker

GitHub Issues in `OkaaJelantik/regresi`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` at the repo root, with architecture decisions in `docs/adr/`. See `docs/agents/domain.md`.
