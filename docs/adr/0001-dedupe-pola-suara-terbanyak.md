# Dedupe pola fitur dengan suara terbanyak

Data mentah berisi 5.269 baris duplikat pola (47,7%) dan 64 pola konflik label (357 baris). Baris dengan pola fitur identik yang tersebar di train dan test membuat akurasi test mengukur hafalan, bukan generalisasi. Keputusan: sebelum split, satu pola fitur menjadi satu baris dengan label suara terbanyak; pola yang suaranya seri dibuang (13 pola, menyisakan 5.772 baris). Alternatif membuang duplikat persis (pola+label sama) ditolak karena pola yang sama dengan label berbeda tetap bocor antar-himpunan.
