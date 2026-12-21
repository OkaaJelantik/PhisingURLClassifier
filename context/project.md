# KONTEKS PROYEK (ON DEMAND)

Ringkasan fakta proyek dari `PRD.md`, kode, data, dan `output/laporan.md` (basis commit `9028c814`). Baca file ini saat butuh detail proyek; jangan baca semua source code secara brute force.

## Tugas
- Mata kuliah Kecerdasan Tiruan, semester 3. Bebas memilih prediksi/klasifikasi; proyek ini klasifikasi biner deteksi website phishing.
- Mengadaptasi 7 tahap skrip referensi dosen `regresi3.py` (read-only): load data, pisah fitur/target, split 80/20, training, evaluasi, prediksi data baru, visualisasi.
- Dataset dari Kaggle, kredibel. Laporan sederhana + demo.

## Data (`dataset/phishing.csv`, read-only)
- 11.054 baris, 32 kolom awal, 0 missing.
- `Index` dibuang (potensi leakage). X = 30 fitur numerik diskrit `{-1,0,1}` (`UsingIP`..`StatsReport`); y = `class`.
- Distribusi: `1` Legitimate 6.157 (55,70%), `-1` Phishing 4.897 (44,30%).
- Split 80/20 `random_state=42`, `stratify=y` → 8.843 latih / 2.211 tes.
- 5.785 pola fitur unik; 5.269 baris duplikat pola; di data tes 1.436 seen / 775 unseen (35,1%).

## Pipeline (`src/pipeline.py`)
- `load_and_split(csv_path="dataset/phishing.csv", test_size=0.2, random_state=42)`.
- `build_models(random_state=42)`: Dummy most_frequent; RandomForest n_estimators=100; SVM `Pipeline(StandardScaler(), SVC(kernel="rbf"))`.
- `evaluate_models(...)`: 5-fold StratifiedKFold + split seen/unseen; pilih model terbaik via max (accuracy, f1_phishing) antara RF & SVM.
- `predict_new_samples(...)`: 3 profil sintetis (aman, phishing tipikal, borderline).
- `save_plots(...)`: `output/confusion_matrix_best.png`, `output/model_comparison.png`.
- `__main__`: load, evaluate, predict, save_plots, self-check.
- `src/demo.ipynb`: 7 tahap notebook yang memanggil fungsi yang sama.

## Hasil (dari `output/laporan.md`)
- Random Forest (terbaik): acc 97,38%, CV 97,09%±0,31%, unseen 96,65%, F1 phishing 0,97, overfit gap 0,0200; CM `[[940,39],[19,1213]]`.
- SVM: acc 96,02%, CV 94,59%±0,77%, unseen 95,35%, CM `[[921,58],[30,1202]]`.
- Dummy: 55,72% (unseen 41,42%).
- Prediksi 3 sampel: aman → 1 Legitimate; phishing tipikal → -1; borderline → -1.

## Guardrail (`PRD.md`)
- Read-only: `dataset/phishing.csv`, `regresi3.py`. Write: `src/`, `output/`.
- Jangan mengarang angka laporan tanpa menjalankan skrip.
- Tanpa deep learning (TF/PyTorch) atau web/GUI (Streamlit/Flask); dependensi dasar saja (pandas, numpy, scikit-learn, matplotlib, seaborn).
- Retry cap 3× per error lalu eskalasi; hentikan jika data/skema ambigu, missing >20%, imbalance >90:10, akurasi <70% atau 100%.
- Checkpoint manusia: setujui fitur/target/preprocessing setelah inspeksi data; review final kode + grafik + laporan.
- Setiap ganti dataset/hyperparameter: jalankan ulang seluruh skrip dan verifikasi Success Criteria PRD.

## Menjalankan
- `uv run python src/pipeline.py`
- `uv run jupyter lab src/demo.ipynb`
- Lingkungan resmi: UV (`uv.lock`), Python >=3.12,<3.13, dependensi di `pyproject.toml` (pandas, numpy, scikit-learn, matplotlib, seaborn, jupyterlab, ipykernel, nbconvert). Warning cache matplotlib/IPython non-fatal.

## Status
- VERIFIED: audit dan guardrails selesai lewat peta wayfinder #1 (6/6 keputusan final di GitHub Issues #1–#7) dan spec #8. `src/pipeline.py` dan `src/demo.ipynb` lulus verifikasi (exit 0, angka identik laporan); tidak ada perubahan kode yang dibutuhkan. Sisa gerbang: review akhir Owner (Checkpoint 2) dan keputusan commit. Audit berikutnya hanya jika ada perubahan dataset/hyperparameter/kode.
