## Problem Statement

Proyek Regresi (Tugas Besar Kecerdasan Tiruan) memilih tema Klasifikasi URL Phishing dengan Random Forest Classifier berdasarkan karakteristik fitur web. Peta wayfinding #1 sudah menghasilkan 6 keputusan final (dataset UCI terverifikasi, judul/fokus RF utama, preprocessing disetujui apa adanya, lingkungan resmi UV, standar bukti "error sudah cukup", laporan 3 bab out of scope sesi development), tetapi keputusan-keputusan itu tersebar di tiket terpisah. Belum ada satu dokumen spec buildable yang merangkum apa yang dibangun dan apa yang tidak, sehingga sisa kerja (review Checkpoint 2, commit, dan potensi tindak lanjut) tidak punya acuan tunggal.

## Solution

Satu spec yang meruntuhkan keputusan peta #1 menjadi rencana yang bisa dieksekusi dan diverifikasi, tanpa menambah fitur, modul, atau tes baru. Spec ini menyatakan bahwa proyek sudah memenuhi PRD dan tema tugas; tidak ada kode produk yang perlu dibangun. Verifikasi akhir adalah menjalankan ulang `src/pipeline.py` lewat UV dan memastikan angka/artefak cocok dengan laporan, lalu review akhir Owner (Checkpoint 2, human).

## User Stories

1. Sebagai Owner proyek, saya ingin satu dokumen spec yang merangkum keputusan peta #1, supaya saya tidak perlu membuka 6 tiket terpisah untuk tahu apa yang sudah diputuskan.
2. Sebagai Owner, saya ingin spec menyatakan dengan jelas bahwa tidak ada fitur/model baru yang dibangun, supaya saya tidak menjalankan tiket implementasi yang tidak perlu.
3. Sebagai Owner, saya ingin spec menautkan keputusan ke tiket asalnya (peta #1 dan tiket #2–#7), supaya setiap klaim bisa dilacak sumbernya.
4. Sebagai mahasiswa, saya ingin tema dan judul final (Klasifikasi URL Phishing Menggunakan Algoritma Random Forest Classifier Berdasarkan Karakteristik Fitur Web) tercermin di spec, supaya tugas tetap sesuai topik mata kuliah.
5. Sebagai mahasiswa, saya ingin spec menegaskan RF sebagai model utama, SVM pembanding, Dummy baseline, supaya narasi laporan dan demo konsisten.
6. Sebagai mahasiswa, saya ingin spec mencatat dataset `dataset/phishing.csv` terverifikasi sebagai turunan UCI "Phishing Websites" (DOI 10.24432/C51W2X, CC BY 4.0) via Kaggle `eswarchandt/phishing-website-detector` v3, supaya kredibilitas data klaimnya bisa dipertanggungjawabkan.
7. Sebagai mahasiswa, saya ingin spec mencatat preprocessing apa adanya (30 fitur diskrit {-1,0,1}, target `class`, split 80/20 `random_state=42` + stratify, `StandardScaler` hanya di Pipeline SVC) dan guardrail read-only dataset/regresi3.py, supaya tidak ada perubahan yang merusak angka laporan.
8. Sebagai mahasiswa, saya ingin spec mencatat lingkungan resmi UV (`uv run python src/pipeline.py`, `uv run jupyter lab src/demo.ipynb`) dan bahwa warning cache non-fatal cukup dicatat, supaya perintah di dokumentasi seragam.
9. Sebagai mahasiswa, saya ingin spec menetapkan standar bukti "error sudah cukup" dan tidak ada eksperimen tambahan wajib, supaya iterasi tidak berputar tanpa arah.
10. Sebagai mahasiswa, saya ingin spec mencatat keterbatasan dataset (47,7% duplikat, 64 pola konflik label, 35,1% unseen) sebagai keterbatasan terdokumentasi, supaya Pembahasan jujur.
11. Sebagai mahasiswa, saya ingin spec menegaskan laporan adalah out of scope sesi development, dengan konteksnya di `context/laporan-docs/`, supaya sesi development tidak membengkak oleh pekerjaan laporan.
12. Sebagai reviewer/Owner, saya ingin spec menyebut verifikasi yang cukup (jalankan ulang pipeline, cocokkan angka laporan), supaya Checkpoint 2 punya prosedur jelas.
13. Sebagai Owner, saya ingin spec menyebut apa yang out of scope (web/GUI, deployment, deep learning, scraping real-time, slide), supaya batasnya tidak ambigu.
14. Sebagai agent sesi berikutnya, saya ingin spec memakai kosakata domain proyek (Phishing/Legitimate, fitur web, CM, dll.) yang konsisten dengan `context/project.md` dan `PRD.md`.
15. Sebagai agent, saya ingin spec tidak memuat path file spesifik di bagian keputusan inti, supaya tidak cepat basi.
16. Sebagai Owner, saya ingin sisa kerja nyata (review Checkpoint 2, commit oleh Owner) tercatat di Further Notes, supaya tidak tertukar dengan pekerjaan agent.

## Implementation Decisions

- Semua keputusan diambil dari peta wayfinding #1 dan tiket #2–#7; tidak ada keputusan baru yang ditambahkan di spec ini.
- Tidak ada modul, fungsi, skema, atau API baru. `src/pipeline.py` dan `src/demo.ipynb` tidak diubah; kuota output (`output/laporan.md`, PNG) tidak berubah.
- Model: Random Forest = model utama; SVC = pembanding; Dummy = baseline.
- Data: `dataset/phishing.csv` read-only, 11.054 baris, 30 fitur diskrit {-1,0,1}, target `class`, tanpa missing; provenance UCI.
- Split: 80/20, `random_state=42`, `stratify=y`; scaler hanya untuk SVC.
- Lingkungan: UV (`uv.lock`, Python >=3.12,<3.13); perintah acuan `uv run python src/pipeline.py` dan `uv run jupyter lab src/demo.ipynb`.
- Bukti: Dummy/RF/SVM pada split yang sama, 5-fold CV, overfit gap seen/unseen, 3 profil sampel sintetis — sudah cukup; laporan wajib memuat penilaian eksplisit "error sudah cukup" + keterbatasan (47,7% duplikat, 64 pola konflik, "real time" = evaluasi berulang).
- Laporan: 3 bab (Pendahuluan, Metodologi umum tanpa teori, Pembahasan); Bab 4–7 dilebur ke Pembahasan; angka hanya dari run aktual; konteks laporan di folder referensi khusus.
- Tidak ada seam tes baru: verifikasi = menjalankan ulang pipeline dan mencocokkan angka/artefak laporan.

## Testing Decisions

- Kode produk tidak berubah, jadi tidak ada tes unit baru. Tes yang ada adalah self-check di dalam pipeline saat dijalankan.
- Seam verifikasi yang dipakai: menjalankan `src/pipeline.py` lewat UV dan memastikan exit 0 + metrik identik laporan (RF akurasi 97,38%, CV 97,09% ± 0,31%; SVM 96,02%; Dummy 55,72%).
- Tes hanya memeriksa perilaku eksternal: keluar 0, angka tercetak, artefak PNG terbentuk, tidak ada fatal warning.
- Prior art: audit awal dan sesi dev sebelumnya menjalankan pipeline yang sama dan mencocokkan laporan.

## Out of Scope

- Implementasi perubahan kode/laporan sebagai deliverable spec ini.
- Aplikasi web/GUI, deployment model, deep learning (TF/PyTorch), scraping URL phishing real-time.
- Pembuatan slide presentasi kecuali diminta terpisah.
- Mengubah `dataset/phishing.csv` atau `regresi3.py` (guardrail read-only PRD).
- Review akhir Owner (Checkpoint 2) — human, di luar spec.

## Further Notes

- Peta sumber: https://github.com/OkaaJelantik/regresi/issues/1 (closed); keputusan: #2 lingkungan UV, #3 standar bukti, #4 judul/fokus, #5 preprocessing, #6 outline laporan, #7 provenance dataset.
- Tindak lanjut opsional yang disebut keputusan #5 (validasi pola konflik, dokumentasi batas atas akurasi) tidak wajib untuk tugas ini.
- Commit `c31801c` memuat dokumen proyek terbaru; sisa kerja: review Checkpoint 2 dan keputusan commit lanjutan ada di tangan Owner.
