# FaunaLens — Animals-10

**Analisis Perbandingan Kinerja CNN dan MobileNetV2 untuk Klasifikasi Citra Sepuluh Jenis Hewan Menggunakan Dataset Animals-10**

| Identitas | Keterangan |
|---|---|
| Nama | Novita Dian Nazarina |
| NIM | 202310370311395 |
| Program studi | Informatika, Universitas Muhammadiyah Malang |
| Mata praktikum | UAP Machine Learning |

## 1. Latar belakang dan tujuan

Klasifikasi citra hewan merupakan salah satu penerapan computer vision yang perlu membedakan spesies dengan variasi pose, warna, ukuran, serta latar belakang. Proyek ini membandingkan CNN yang dilatih dari awal dengan MobileNetV2 berbasis transfer learning untuk mengukur perbedaan kemampuan klasifikasi pada 10 kelas. Hasil penelitian ditampilkan melalui web AI interaktif.

**Pertanyaan eksperimen:** Model mana yang memiliki macro F1-score lebih baik pada data uji yang sama? Bagaimana perbedaan accuracy, precision, recall, waktu pelatihan, jumlah parameter, ukuran model, dan kesalahan antar kelas?

## 2. Dataset

- Sumber asli: [Animals-10 (Kaggle, alessiocorrado99)](https://www.kaggle.com/datasets/alessiocorrado99/animals10).
- Unduh versi asli, bukan versi hasil pembersihan pihak ketiga.
- Ada 10 kategori dan 26.179 citra valid berdasarkan eksperimen yang telah selesai. Modul UAP mensyaratkan 5.000 gambar (3.000 jika tidak dapat menemukan 5.000) dan minimal 3 kelas.
- Folder label asli menggunakan bahasa Italia, dipetakan ke label Inggris lalu Bahasa Indonesia.

| Folder | Label | Bahasa Indonesia |
|---|---|---|
| farfalla | butterfly | Kupu-kupu |
| gatto | cat | Kucing |
| gallina | chicken | Ayam |
| mucca | cow | Sapi |
| cane | dog | Anjing |
| elefante | elephant | Gajah |
| cavallo | horse | Kuda |
| pecora | sheep | Domba |
| ragno | spider | Laba-laba |
| scoiattolo | squirrel | Tupai |

## 3. Metodologi dan skenario pengujian

1. Scan seluruh folder kelas, validasi file dengan PIL, dan hapus file dengan hash SHA-256 identik. Jika hash yang sama berlabel berbeda, gambar tersebut dikeluarkan. Near-duplicate yang berbeda secara byte belum diuji.
2. Pembagian stratified 70% train, 15% validation, 15% test, seed=42. Kedua model memakai **manifest yang sama**; tidak melakukan split per model.
3. Resize 224×224 RGB, augmentasi on-the-fly pada training saja (flip horizontal, rotasi kecil, zoom). Tiap iterasi menerapkan satu transformasi gabungan per citra asli, tidak menambah file statis. Ini bukan augmentasi untuk menggandakan ukuran dataset; rasio file asli:salinan statis tetap 1:0.
4. CNN menerima piksel 0–255 lalu rescale ke 0–1. MobileNetV2 menerima nilai 0–255 lalu rescale ke -1–1 sesuai preprocessing ImageNet. Transformasi ini disimpan **di dalam model**, sehingga aplikasi tidak melakukan normalisasi ganda.
5. Kedua model menggunakan classifier GlobalAveragePooling2D, dropout 0,25, dense 10 dan softmax; Adam 0,001, sparse categorical crossentropy, batch 32, maks. 20 epoch, reduce LR dan early stopping validation loss (patience 4).
6. Evaluasi checkpoint terbaik berdasarkan validation loss di test set yang tidak digunakan untuk training atau pemilihan checkpoint. Macro F1 menjadi metrik utama, bersama accuracy, macro precision, macro recall, weighted F1, confusion matrix dan laporan kelas. Waktu training, ukuran model, dan parameter turut ditampilkan.

| Skenario | CNN | MobileNetV2 |
|---|---|---|
| Bobot awal | Random | ImageNet |
| Ekstraktor | Empat blok konvolusi 32/64/128/256 | Backbone MobileNetV2 tanpa top; dibekukan |
| Yang dilatih | Semua layer trainable | Classifier saja (feature extraction) |
| Input | 224×224×3 | 224×224×3 |
| Split & evaluasi | Manifest yang sama | Manifest yang sama |

Perbandingan ini menguji dua pendekatan praktis (from scratch vs pretrained), bukan mengisolasi efek arsitektur saja. Jika MobileNetV2 lebih unggul, bobot pralatih juga dapat berkontribusi. Eksperimen awal tidak melakukan fine-tuning; peningkatan opsional bisa diuji terpisah menggunakan validation set, tidak memilih hyperparameter berdasarkan test set.

## 4. Training ulang (opsional)

**Model hasil training Colab telah disertakan. Tidak perlu mengulang training untuk memakai web.** Jika ingin mereproduksi eksperimen di Colab, gunakan `Training_Animals10_Novita_Colab.ipynb` dan ZIP dataset di Drive. Alternatifnya, gunakan Kaggle:

1. Buka [dataset Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) dan buat notebook Kaggle atau impor `Training_Animals10.ipynb`.
2. Tambahkan dataset Animals-10 lewat **Add Input**. Pilih accelerator GPU. Aktifkan Internet jika bobot ImageNet belum tersedia di cache (MobileNetV2 membutuhkannya).
3. Jalankan semua cell dari atas ke bawah. Cell konfigurasi otomatis mencari dataset di `/kaggle/input`; ubah `DATA_DIR` jika diperlukan.
4. Setelah training selesai, notebook menampilkan tabel dan grafik hasil asli serta membuat `/kaggle/working/FaunaLens_artifacts.zip`.
5. Unduh ZIP hasil, ekstrak folder `artifacts/` ke direktori proyek ini (ganti file dengan output hasil training). Jangan mengunduh bobot ImageNet secara manual atau mengubah arsitektur tanpa memperbarui eksperimen.

## 5. Cara menjalankan di Windows (VS Code)

Ekstrak ZIP ke lokasi singkat seperti `C:\FaunaLens_Novita` untuk menghindari batas panjang path Windows saat memasang TensorFlow. Buka PowerShell di folder yang berisi `app.py`. Jika sudah ada lingkungan virtual yang berfungsi, langsung jalankan web dengan interpreter tersebut.

Gunakan Python 3.12 (64-bit). Dependensi TensorFlow 2.22.0 dan Keras 3.15.1 sesuai versi yang tercatat pada hasil training Colab. Aplikasi prediksi dapat berjalan pada CPU. Untuk training GPU, gunakan Colab atau lingkungan GPU yang sesuai.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Jika ingin melakukan training lokal:** unduh dataset dari Kaggle, ekstrak ke `data/` (misalnya `data/raw-img/cane/...`). Kemudian:

```powershell
.venv\Scripts\python.exe train.py --data-dir data
```

Karena hasil training sudah disertakan di `artifacts/`, langsung jalankan aplikasi:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

## 6. Hasil dan analisis

**Status: kedua model telah dilatih dan dievaluasi di Colab pada 27 Desember 2026.** Seluruh hasil aktual disertakan di `artifacts/`. Tab Evaluasi menampilkan grafik perbandingan, learning curve, confusion matrix, dan precision/recall/F1 tiap kelas.

| Metrik pada test set (3.927 citra) | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 66,28% | 96,69% |
| Precision macro | 65,31% | 96,38% |
| Recall macro | 66,29% | 96,56% |
| F1 macro | 63,86% | 96,46% |
| Epoch dijalankan | 16 | 20 |
| Best epoch (validation loss) | 12 | 18 |
| Waktu pelatihan (detik) | 1906,53 | 1452,10 |
| Parameter | 392.426 | 2.270.794 |
| Ukuran model (MB) | 4,80 | 9,80 |

MobileNetV2 unggul dengan selisih akurasi 30,40 poin persentase dan macro F1 32,61 poin persentase. Total data 26.179 citra: 18.325 training, 3.927 validation, dan 3.927 test. Hasil ini berasal dari satu pembagian data; tidak mengukur generalisasi pada dataset eksternal.

Sumber hasil: `comparison.csv`, `dataset_summary.json` dan file evaluasi lainnya dari run Colab `20261227_043948_636535`. Model merupakan checkpoint asli, tidak dilatih ulang maupun dimodifikasi.

Jelaskan hasil kepada asisten praktikum:

- Model yang memperoleh macro F1 tertinggi dan selisih accuracy/macro F1 dalam poin persentase, berdasarkan tabel aktual.
- Kelas dengan F1 rendah dan pasangan kelas yang sering tertukar, berdasarkan confusion matrix.
- Indikasi overfit: training accuracy meningkat tetapi validation loss memburuk; lihat kurva aktual.
- Trade-off kualitas, jumlah parameter, waktu training, dan ukuran checkpoint; jangan menyimpulkan MobileNetV2 selalu lebih cepat karena perbedaan perangkat keras atau epoch.
- Grad-CAM menyorot area berkontribusi positif pada logit kelas teratas; bukan bukti lokalisasi anatomis atau penjelasan sebab-akibat.

## 7. Fitur web

Dari beranda, pilih **Unggah foto** atau **Buka kamera**, pilih model, lalu tekan **Klasifikasikan foto**. Klik salah satu dari sepuluh gambar contoh untuk langsung menjalankan kedua model. Gambar utama dan contoh dibuat dengan generator gambar khusus untuk antarmuka dan tidak masuk ke data latih atau data uji. Hasil prediksi contoh dihitung langsung oleh model.

### Grafik dan tabel

- Di **Evaluasi model**, pilih akurasi atau loss pada kurva. Pilih model untuk melihat matriks dalam jumlah foto atau persentase per baris, contoh jenis hewan yang sering tertukar, dan rincian F1. File CSV skor berasal dari laporan asli model yang dipilih.
- Di **Dataset**, diagram menunjukkan jumlah dan porsi data latih, validasi, dan uji. Rincian per hewan dihitung dari `artifacts/split_manifest.csv` dan dicocokkan dengan `dataset_summary.json`. Panjang batang mengikuti jumlah foto relatif terhadap kelas terbesar. CSV pembagian mengikuti urutan tampilan.
- Jika memperbarui FaunaLens versi Album, salin `app.py`, `album_reports.py` dan `static/reports.css` ke posisi yang sama. Pertahankan folder `artifacts/` beserta modelnya. Tidak ada paket tambahan atau pelatihan ulang.

Folder `static/` dan `.streamlit/config.toml` harus ikut disalin. Jalankan Streamlit dari direktori yang berisi `app.py` supaya aset lokal dimuat. Tipografi menggunakan Bricolage Grotesque, DM Sans, dan Caveat dengan lisensi di `static/fonts/`.

- Upload gambar dan pengambilan foto melalui kamera.
- Prediksi CNN, MobileNetV2, atau keduanya pada satu citra.
- Probabilitas 10 kelas, peringatan jika probabilitas tertinggi rendah, dan Grad-CAM.
- Halaman evaluasi aktual dengan grafik interaktif, confusion matrix, dan unduh CSV.
- Profil dataset dan langkah eksperimen.

## 8. Deployment dan GitHub

1. Buat repository GitHub baru (contoh `faunalens-animals10`). Pastikan `app.py`, `album_reports.py`, `static/`, `.streamlit/config.toml`, `data_utils.py`, `train.py`, `requirements.txt`, `README.md`, notebook, serta `artifacts/` hasil eksperimen ikut di-commit. Data mentah diabaikan oleh `.gitignore`.
2. Masuk [Streamlit Community Cloud](https://share.streamlit.io/), pilih repository, branch, lalu main file `app.py`. Jika diminta, pilih Python 3.12 di Advanced settings.
3. Setelah aplikasi berjalan, uji prediksi untuk masing-masing model dan akses dari perangkat lain.
4. Isi dua tautan berikut dengan link aktual dan salin ke spreadsheet UAP.

- GitHub: **belum dibuat**
- Live demo: **belum di-deploy**

> Jangan memasukkan credential/token Kaggle atau file besar dataset ke GitHub. Jika model terlalu besar untuk GitHub, gunakan penyimpanan yang didukung deployment dan sesuaikan loading model.

## 9. Struktur proyek

```
FaunaLens_Novita/
├── app.py                     # Navigasi dan prediksi Streamlit
├── album_reports.py           # Grafik dan tabel Evaluasi model dan Dataset
├── train.py                   # training, checkpoint, metrics
├── data_utils.py              # validation, label mapping, split
├── Training_Animals10.ipynb   # notebook self-contained
├── requirements.txt
├── identitas.md
├── static/                    # CSS, ilustrasi WebP, dan font lokal
├── .streamlit/config.toml
├── data/README.md
├── Training_Animals10_Novita_Colab.ipynb # notebook Colab
├── artifacts/                 # model Keras dan evaluasi aktual
└── tests/test_data_utils.py
```
