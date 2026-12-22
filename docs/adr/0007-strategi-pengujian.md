# Pengujian invariant dan e2e fixture kecil

Pytest menjadi dev dependency. Tes berisi invariant unit (aturan dedupe, pola konflik dan seri, split deterministik/terstratifikasi/tanpa overlap pola, skema config) dan tes e2e CLI dengan fixture kecil yang memastikan artefak dan manifest terbentuk. Tidak ada assertion terhadap angka accuracy tertentu; run data penuh dilakukan manual. Alternatif golden metric snapshot ditolak karena rapuh terhadap perubahan wajar dan mengunci angka yang belum final.
