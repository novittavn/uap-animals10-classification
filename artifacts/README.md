# Hasil training asli — FaunaLens

Artefak ini berasal dari Google Colab, run 20261227_043948_636535 pada 27 Desember 2026. Model CNN dan MobileNetV2 sudah dilatih dan diuji; kedua model disertakan tanpa modifikasi.

- `cnn.keras` dan `mobilenetv2.keras`: checkpoint model.
- `comparison.csv` dan `*_metrics.json`: hasil evaluasi.
- `*_history.csv`: riwayat pelatihan.
- `*_confusion.csv`, `*_report.csv`, `*_predictions.csv`: hasil pengujian.
- `dataset_summary.json` dan `split_manifest.csv`: statistik dan pembagian dataset.

Model menerima input RGB 224 × 224, piksel 0–255. Normalisasi sudah ada di dalam model. Tidak perlu mengunduh dataset atau training ulang untuk menjalankan web.
