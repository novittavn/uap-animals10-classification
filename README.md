# Analisis Perbandingan Kinerja CNN dan MobileNetV2 untuk Klasifikasi Citra Sepuluh Jenis Hewan Menggunakan Dataset Animals-10

## Deskripsi Proyek

Proyek ini merupakan bagian dari tugas Ujian Akhir Praktikum (UAP) Machine Learning yang bertujuan untuk membandingkan kinerja dua arsitektur deep learning, yaitu Convolutional Neural Network (CNN) dan MobileNetV2, dalam mengklasifikasikan citra ke dalam sepuluh kategori hewan.

Dataset yang digunakan adalah **Animals-10** yang diperoleh dari Kaggle.

## Dataset

- **Nama:** Animals-10
- **Sumber:** Kaggle
- **Link:** https://www.kaggle.com/datasets/alessiocorrado99/animals10
- **Jumlah kelas:** 10 kategori hewan

Kategori hewan:
1. Dog (Anjing)
2. Cat (Kucing)
3. Horse (Kuda)
4. Spider (Laba-laba)
5. Butterfly (Kupu-kupu)
6. Chicken (Ayam)
7. Sheep (Domba)
8. Cow (Sapi)
9. Squirrel (Tupai)
10. Elephant (Gajah)

## Metode

Dua model yang akan digunakan:

1. **Convolutional Neural Network (CNN)**  
   Model deep learning yang digunakan untuk mempelajari pola dan fitur pada citra secara otomatis.

2. **MobileNetV2**  
   Arsitektur CNN yang efisien dan menggunakan pendekatan transfer learning untuk proses klasifikasi citra.

## Tahapan Pengerjaan

1. Pengumpulan dan eksplorasi dataset Animals-10.
2. Preprocessing dan pembagian dataset.
3. Pembangunan dan pelatihan model CNN.
4. Pembangunan dan pelatihan model MobileNetV2.
5. Evaluasi dan perbandingan performa kedua model.
6. Pembuatan aplikasi klasifikasi citra hewan.
7. Dokumentasi dan pengujian hasil.

## Teknologi yang Digunakan

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- GitHub

## Struktur Repository

```text
uap-animals10-classification/
├── app/
│   └── app.py
├── dataset/
│   └── README.md
├── models/
│   └── README.md
├── notebooks/
│   └── README.md
├── .gitignore
├── requirements.txt
└── README.md
```

## Evaluasi Model

Kinerja kedua model akan dibandingkan menggunakan beberapa metrik evaluasi:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Hasil evaluasi akan ditambahkan setelah proses pelatihan dan pengujian model selesai.

## Tujuan Akhir

Menghasilkan sistem klasifikasi citra hewan serta mengetahui perbandingan kinerja model CNN dan MobileNetV2 berdasarkan hasil evaluasi pada dataset Animals-10.

---

**Project:** Ujian Akhir Praktikum Machine Learning  
**Repository:** uap-animals10-classification
