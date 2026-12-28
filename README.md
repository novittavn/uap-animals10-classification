# FaunaLens — Klasifikasi hewan dari foto

**[Buka live demo FaunaLens](https://uap-ml-novi.streamlit.app/)** · [Repositori GitHub](https://github.com/novittavn/uap-animals10-classification) · [Hasil evaluasi (CSV)](artifacts/comparison.csv)

FaunaLens mengenali sepuluh jenis hewan dan menampilkan **Unknown** jika bukti visual atau skor prediksi terlalu rendah. Pengguna dapat membandingkan prediksi dua model pada foto yang sama dan melihat bagian gambar yang berkontribusi pada setiap prediksi.

**Hasil utama.** Pada 3.927 foto uji, MobileNetV2 mengenali 3.797 foto dengan benar (96,69%) dan CNN sederhana mengenali 2.603 foto (66,28%). F1 makro masing-masing mencapai 96,46% dan 63,86%.

**Judul proyek UAP**  
Analisis Perbandingan Kinerja CNN dan MobileNetV2 untuk Klasifikasi Citra Sepuluh Jenis Hewan Menggunakan Dataset Animals-10

| Identitas | Keterangan |
|---|---|
| Nama | Novita Dian Nazarina |
| NIM | 202310370311395 |
| Program studi | Informatika, Universitas Muhammadiyah Malang |
| Mata praktikum | UAP Machine Learning |

## 1. Latar belakang dan tujuan

Pose, pencahayaan, dan latar belakang dapat mengubah tampilan hewan dalam foto. Jumlah contoh untuk tiap jenis hewan juga berbeda. Sebagai contoh, dataset ini memuat 4.863 foto anjing dan 1.446 foto gajah. Akurasi keseluruhan dapat menyamarkan kesalahan pada kelas dengan sedikit foto.

Proyek ini membandingkan CNN sederhana yang belajar dari awal dengan MobileNetV2 yang memanfaatkan bobot pralatih ImageNet. Pertanyaan utamanya adalah model mana yang menghasilkan **F1 makro tertinggi** ketika diuji pada foto yang sama. F1 makro memberi bobot yang sama kepada setiap kelas. Analisis juga mencakup jenis hewan yang sering tertukar, waktu pelatihan, dan ukuran model.

## 2. Mencoba aplikasi

[Buka FaunaLens di Streamlit Community Cloud](https://uap-ml-novi.streamlit.app/) untuk mencoba aplikasi tanpa instalasi.

1. Pilih satu foto contoh di beranda untuk langsung membandingkan kedua model. Untuk memakai foto sendiri, pilih **Unggah foto** atau **Buka kamera**. Aplikasi menerima berkas JPG, JPEG, PNG, dan WebP hingga 10 MB.
2. Pilih **CNN**, **MobileNetV2**, atau **Bandingkan keduanya**. Aktifkan **Tampilkan Grad-CAM** jika ingin melihat area yang memengaruhi prediksi, lalu klik **Klasifikasikan foto**.
3. Baca skor tiap kelas. Pada Grad-CAM, warna hangat menunjukkan area yang berkontribusi positif terhadap skor kelas teratas. Area tersebut bisa mencakup latar belakang.
4. Buka **Evaluasi model** untuk melihat kurva akurasi dan loss, matriks kesalahan, serta skor per kelas. Buka **Dataset** untuk memeriksa pembagian foto per jenis hewan. Tabel hasil dapat diunduh dalam format CSV.

### Kapan hasilnya Unknown?

**Unknown** berarti FaunaLens belum dapat menentukan jenis hewan. Coba ambil foto yang lebih dekat, terang, dan hanya memuat satu hewan. Buka **Alasan hasil** untuk melihat skor yang menyebabkan penolakan. Grafik probabilitas dan Grad-CAM hanya muncul untuk prediksi yang diterima.

Aplikasi memakai [dua pemeriksaan](rejection.py) saat memproses foto. Model tetap memiliki sepuluh kelas dan menggunakan bobot yang sama.

1. **Kecocokan visual.** Untuk semua mode, termasuk CNN saja, aplikasi mengambil fitur MobileNetV2 sebelum lapisan klasifikasi. Aplikasi menghitung kemiripan kosinus antara vektor fitur dan vektor bobot kelas teratas MobileNetV2 setelah mengurangi rata-rata bobot antarkelas. Skor di bawah 0,125 membuat semua hasil menjadi Unknown. Skor ini bukan probabilitas.
2. **Keyakinan tiap model.** Jika ciri foto lolos, aplikasi memeriksa skor softmax tertinggi masing-masing model. Skor di bawah 35% untuk CNN atau 80% untuk MobileNetV2 menghasilkan Unknown pada model tersebut. Pada CNN, skor yang diterima tetapi masih di bawah 60% disertai peringatan.

Ambang awal ini bersifat eksperimental. Penentuannya mempertimbangkan sebaran skor pada hasil uji lama dan contoh terbatas, termasuk foto hewan, objek lain, serta wajah. Foto hewan bisa ditolak dan objek lain bisa lolos. Angka evaluasi 10 kelas di bawah berasal dari eksperimen awal sebelum penyaringan. Untuk mengukur kemampuan menolak foto asing, diperlukan pengujian terpisah pada foto baru dari dalam dan luar kelas. Periksa kembali ambang jika mengganti bobot model.

Gambar beranda dan contoh dibuat khusus untuk antarmuka menggunakan generator gambar. Gambar tersebut tidak masuk dalam data latih, validasi, atau uji.

## 3. Instalasi dan penggunaan lokal

Model terlatih tersedia di [folder hasil eksperimen](artifacts/README.md). Aplikasi dapat dijalankan dengan CPU tanpa mengunduh dataset mentah atau melatih ulang model.

### Windows dan PowerShell

Siapkan Git serta Python 3.13 64-bit. Jalankan perintah berikut untuk mengambil proyek. Jika repositori sudah ada di laptop, langsung buka terminal di folder yang memuat `app.py`.

```powershell
git clone https://github.com/novittavn/uap-animals10-classification.git
Set-Location uap-animals10-classification
```

Buat lingkungan virtual dan instal pustaka dari [requirements.txt](requirements.txt). Lokasi lingkungan virtual yang pendek membantu menghindari batas panjang jalur Windows saat memasang TensorFlow.

```powershell
python -m venv "$HOME\fl313"
& "$HOME\fl313\Scripts\python.exe" -m pip install --upgrade pip
& "$HOME\fl313\Scripts\python.exe" -m pip install -r requirements.txt
```

Untuk menjalankan aplikasi sekarang atau pada sesi berikutnya, gunakan perintah ini dari direktori proyek.

```powershell
& "$HOME\fl313\Scripts\python.exe" -m streamlit run app.py
```

Buka alamat lokal yang muncul di terminal, biasanya [http://localhost:8501](http://localhost:8501). Tekan `Ctrl+C` untuk menghentikan server.

### Linux dan macOS

Dari direktori proyek dengan Python 3.12 atau 3.13, jalankan perintah berikut.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## 4. Dataset dan persiapan citra

Sumber data adalah [Animals-10 dari alessiocorrado99 di Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10). Sebanyak **26.179 foto asli dari 10 kelas** lolos pemeriksaan. Nama folder berbahasa Italia dipetakan ke label model dalam bahasa Inggris dan ditampilkan dalam bahasa Indonesia.

| Hewan | Folder asli | Label model | Jumlah foto |
|---|---|---|---:|
| Kupu-kupu | `farfalla` | `butterfly` | 2.112 |
| Kucing | `gatto` | `cat` | 1.668 |
| Ayam | `gallina` | `chicken` | 3.098 |
| Sapi | `mucca` | `cow` | 1.866 |
| Anjing | `cane` | `dog` | 4.863 |
| Gajah | `elefante` | `elephant` | 1.446 |
| Kuda | `cavallo` | `horse` | 2.623 |
| Domba | `pecora` | `sheep` | 1.820 |
| Laba-laba | `ragno` | `spider` | 4.821 |
| Tupai | `scoiattolo` | `squirrel` | 1.862 |
| **Total** | | | **26.179** |

### Pembagian data

[Kode praproses](data_utils.py) memeriksa berkas dengan Pillow dan mencari duplikat identik melalui SHA-256. Pada eksperimen ini, tidak ditemukan foto rusak, duplikat identik, atau konflik label pada berkas identik. Foto yang berbeda secara byte tetapi terlihat sangat mirip masih mungkin tersisa.

Kedua model menggunakan daftar foto yang sama dari `artifacts/split_manifest.csv`. Pembagian berstrata dengan seed 42 menjaga proporsi tiap jenis hewan di setiap kelompok.

| Kelompok | Jumlah foto | Porsi | Fungsi |
|---|---:|---:|---|
| Latih | 18.325 | 70% | Memperbarui bobot model |
| Validasi | 3.927 | 15% | Menyesuaikan laju belajar dan memilih bobot terbaik |
| Uji | 3.927 | 15% | Mengukur kinerja akhir setelah bobot dipilih |

Setiap foto dikoreksi orientasinya, dikonversi ke RGB, lalu diubah ukurannya menjadi 224 × 224 piksel dengan interpolasi bilinear. Saat pelatihan, model menerapkan pembalikan horizontal, rotasi acak (faktor 0,07), dan zoom acak (faktor 0,1). Transformasi berjalan saat batch diproses dan tidak menambah salinan permanen. Jumlah 26.179 hanya menghitung foto asli. Augmentasi acak dinonaktifkan saat validasi, pengujian, dan prediksi web.

[Rincian jumlah foto dan konfigurasi eksperimen](artifacts/dataset_summary.json)

## 5. Arsitektur dan pelatihan

Kedua pendekatan menggunakan jaringan saraf konvolusional. Sebutan **CNN** pada antarmuka merujuk pada model sederhana empat blok. MobileNetV2 memakai transfer learning dengan ekstraktor fitur yang dibekukan.

| Komponen | CNN sederhana | MobileNetV2 |
|---|---|---|
| Bobot awal | Acak | ImageNet |
| Masukan | RGB 224 × 224 × 3 | RGB 224 × 224 × 3 |
| Normalisasi dalam model | x / 255 | x / 127,5 − 1 |
| Ekstraktor fitur | Empat blok Conv2D 3 × 3 dengan 32, 64, 128, dan 256 filter | MobileNetV2 tanpa lapisan klasifikasi ImageNet |
| Lapisan yang dilatih | Seluruh lapisan dengan bobot yang dapat dilatih | Lapisan klasifikasi akhir, sebanyak 12.810 parameter |

CNN sederhana menggunakan batch normalization dan ReLU pada tiap blok, serta max pooling pada tiga blok pertama. Kedua model merangkum peta fitur dengan global average pooling, lalu memakai dropout 25%, lapisan Dense dengan sepuluh keluaran, dan softmax. Aplikasi mengirim piksel dalam rentang 0–255 karena model sudah memuat normalisasi masing-masing.

[Program pelatihan](train.py) menggunakan Adam dengan laju belajar awal 0,001, loss `sparse_categorical_crossentropy`, batch hingga 32 foto, dan batas 20 epoch. Jika loss validasi tidak membaik selama dua epoch, laju belajar dikurangi setengah hingga batas bawah 0,000001. Pelatihan berhenti lebih awal setelah empat epoch tanpa perbaikan. Untuk pengujian, program memuat kembali checkpoint dengan loss validasi terendah.

## 6. Hasil dan analisis

Kedua model dilatih di Google Colab pada 27 Desember 2026. Hasil berikut berasal dari eksperimen `20261227_043948_636535` dengan **3.927 foto uji yang sama**.

| Metrik | CNN sederhana | MobileNetV2 |
|---|---:|---:|
| Prediksi benar | 2.603 | 3.797 |
| Prediksi salah | 1.324 | 130 |
| Akurasi | 66,28% | **96,69%** |
| Precision makro | 65,31% | **96,38%** |
| Recall makro | 66,29% | **96,56%** |
| F1 makro | 63,86% | **96,46%** |
| F1 berbobot | 66,36% | **96,70%** |
| Epoch terbaik / dijalankan | 12 / 16 | 18 / 20 |
| Waktu pelatihan | 31 menit 47 detik | 24 menit 12 detik |
| Parameter total | 392.426 | 2.270.794 |
| Ukuran model | 4,80 MB | 9,80 MB |

### Apa yang membedakan hasil kedua model?

- **Kinerja keseluruhan.** MobileNetV2 menghasilkan 1.194 prediksi benar lebih banyak. Berdasarkan [nilai asli sebelum pembulatan](artifacts/comparison.csv), selisih akurasi mencapai 30,40 poin persentase dan selisih F1 makro mencapai 32,61 poin persentase.
- **Kinerja per kelas.** F1 MobileNetV2 lebih tinggi pada seluruh kelas. Nilai tertingginya terdapat pada gajah (99,07%) dan terendah pada sapi (92,58%). Lihat laporan [CNN](artifacts/cnn_report.csv) dan [MobileNetV2](artifacts/mobilenetv2_report.csv).
- **Kesalahan prediksi.** Pada [matriks CNN](artifacts/cnn_confusion.csv), 101 foto laba-laba diprediksi sebagai kupu-kupu. Pada [matriks MobileNetV2](artifacts/mobilenetv2_confusion.csv), kesalahan terbanyak adalah 14 foto anjing diprediksi sebagai kuda. Baris menunjukkan kelas asli dan kolom menunjukkan prediksi.
- **Perubahan selama latihan.** Pada [CNN](artifacts/cnn_history.csv), akurasi latih naik dari 67,54% pada epoch 12 menjadi 70,18% pada epoch 16, sedangkan akurasi validasi turun dari 67,28% menjadi 53,48%. Pola ini mengindikasikan potensi overfitting. Checkpoint yang dipakai berasal dari epoch 12. Pada [MobileNetV2](artifacts/mobilenetv2_history.csv), loss validasi mencapai nilai terendah pada epoch 18.
- **Biaya komputasi.** Berkas MobileNetV2 lebih besar, tetapi waktu latihnya lebih singkat dalam eksperimen ini. Pembekuan ekstraktor fitur membatasi jumlah parameter yang diperbarui. Waktu prediksi per foto dan konsumsi memori belum diukur.

**Kesimpulan.** MobileNetV2 memberikan hasil terbaik untuk sepuluh kelas pada pembagian data ini. Karena arsitektur dan bobot awal berbeda, eksperimen ini belum memisahkan kontribusi masing-masing faktor. Pengujian pada dataset eksternal masih diperlukan untuk menilai kemampuan model menghadapi kondisi baru.

## 7. Reproduksi eksperimen dan pengujian

Pelatihan ulang bersifat opsional. Gunakan dataset asli dari Kaggle dan pilih salah satu cara berikut.

- **Google Colab** — Buka [notebook Colab](Training_Animals10_Novita_Colab.ipynb), simpan arsip dataset di Google Drive, sesuaikan `ZIP_PATH`, lalu jalankan sel secara berurutan.
- **Kaggle** — Impor [notebook Kaggle](Training_Animals10.ipynb), tambahkan Animals-10 melalui **Add Input**, dan jalankan seluruh sel. Aktifkan internet jika perlu mengunduh bobot awal ImageNet.
- **Lokal** — Ikuti [petunjuk folder data](data/README.md). Contoh PowerShell berikut menyimpan hasil baru di folder terpisah agar checkpoint yang dipakai aplikasi tetap utuh.

```powershell
& "$HOME\fl313\Scripts\python.exe" train.py --data-dir data --output artifacts_baru
```

Untuk memeriksa pembagian data, konsistensi metrik, pemuatan model, prediksi, dan Grad-CAM, jalankan pengujian dari direktori proyek.

```powershell
& "$HOME\fl313\Scripts\python.exe" -m unittest discover -s tests -v
& "$HOME\fl313\Scripts\python.exe" tests/smoke_app.py
```

## 8. Struktur proyek dan deployment

| Lokasi | Fungsi |
|---|---|
| [app.py](app.py) | Beranda, unggahan, kamera, prediksi, dan Grad-CAM |
| [rejection.py](rejection.py) dan [tes penyaringan](tests/test_rejection.py) | Kecocokan visual, ambang keyakinan, dan pengujian keputusan Unknown |
| [album_reports.py](album_reports.py) | Grafik dan tabel evaluasi model serta dataset |
| [data_utils.py](data_utils.py) dan [train.py](train.py) | Praproses, pembagian data, pelatihan, dan evaluasi |
| [artifacts/](artifacts/README.md) | Model Keras, prediksi, riwayat pelatihan, dan metrik |
| [requirements.txt](requirements.txt) | Versi TensorFlow, Keras, Streamlit, dan pustaka pendukung |
| `static/` dan [konfigurasi Streamlit](.streamlit/config.toml) | Gambar, font, CSS, dan pengaturan penyajian aset lokal |
| [Tes data](tests/test_data_utils.py), [tes hasil](tests/test_artifacts.py), dan [tes aplikasi](tests/smoke_app.py) | Pemeriksaan data, hasil eksperimen, dan alur prediksi |

FaunaLens berjalan di Streamlit Community Cloud dari branch `main` dengan berkas utama `app.py`. Model `artifacts/cnn.keras` dan `artifacts/mobilenetv2.keras` tersedia di repositori.

**Tautan pengumpulan UAP**

- **GitHub** — [github.com/novittavn/uap-animals10-classification](https://github.com/novittavn/uap-animals10-classification)
- **Live demo** — [uap-ml-novi.streamlit.app](https://uap-ml-novi.streamlit.app/)
