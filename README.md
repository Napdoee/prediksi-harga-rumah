# 🏠 Prediksi Harga Rumah California — Tugas Praktikum 10

Aplikasi Streamlit untuk memprediksi **median harga rumah** (`MedHouseVal`) pada
blok sensus di California berdasarkan dataset *California Housing*.

## Deskripsi Proyek

Model regresi dilatih untuk memprediksi nilai median harga rumah dari 6 atribut
karakteristik wilayah. Seluruh proses *preprocessing* (imputasi + standardisasi)
dan model dibungkus dalam satu `Pipeline` scikit-learn lalu diserialisasi dengan
`joblib`, sehingga aplikasi dapat menerima input mentah langsung dari pengguna.

### Dataset

- **Sumber**: StatLib Repository — <https://lib.stat.cmu.edu/datasets/houses.zip>
- **Referensi**: [California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
- **Jumlah data**: 20.640 baris × 9 kolom
- **Target**: `MedHouseVal` — median harga rumah dalam ratusan ribu USD (0,15 – 5,00)

### Atribut yang Digunakan (6 dari 8)

| Atribut     | Deskripsi                                    | Rentang       |
|-------------|----------------------------------------------|---------------|
| `MedInc`    | Median pendapatan rumah tangga (10 ribu USD) | 0,50 – 15,00  |
| `HouseAge`  | Median umur rumah (tahun)                    | 1 – 52        |
| `AveRooms`  | Rata-rata jumlah kamar per rumah             | 0,85 – 141,91 |
| `AveOccup`  | Rata-rata jumlah penghuni per rumah          | 0,69 – 1243,3 |
| `Latitude`  | Lintang                                      | 32,54 – 41,95 |
| `Longitude` | Bujur                                        | -124,35 – -114,31 |

Atribut `AveBedrms` dan `Population` tidak digunakan karena kontribusinya paling
kecil terhadap performa model (diverifikasi melalui percobaan: R² 0,8453 dengan
6 atribut vs 0,8347 dengan 8 atribut).

### Algoritma

**HistGradientBoostingRegressor** (scikit-learn) — dipilih setelah membandingkan
beberapa kandidat pada data uji:

| Algoritma               | R² (data uji) | RMSE   |
|-------------------------|---------------|--------|
| LinearRegression        | 0,5823        | 0,7398 |
| Ridge                   | 0,5823        | 0,7398 |
| RandomForestRegressor   | 0,8082        | 0,5013 |
| GradientBoostingRegressor | 0,7742      | 0,5440 |
| **HistGradientBoosting** | **0,8453**   | **0,4502** |

### Metrik Evaluasi

| Metrik          | Nilai              | Keterangan                    |
|-----------------|--------------------|-------------------------------|
| R² (data uji)   | 0,8453             | 84,5% variansi terjelaskan    |
| RMSE            | 0,4502             | ≈ 45,0 ribu USD               |
| MAE             | 0,2935             | ≈ 29,3 ribu USD               |
| CV R² (5-fold)  | 0,8425 ± 0,0051    | konsisten, tidak overfitting  |

*Pembagian data: 80% latih (16.512) / 20% uji (4.128), `random_state=42`.*

### Versi Library

```
python        == 3.13.5
streamlit     == 1.68.0
scikit-learn  == 1.9.1
pandas        == 3.0.5
numpy         == 2.4.4
joblib        == 1.6.0
```

## Struktur Proyek

```
TugasPraktikum/
├── app.py                       # Aplikasi Streamlit
├── train_model.py               # Skrip pelatihan + evaluasi + serialisasi
├── requirements.txt             # Dependensi (versi sesuai)
├── README.md
├── INFORMASI_DATASET.md         # Lembar informasi dataset (statistik lengkap)
├── LAPORAN_PENGUJIAN.md         # Skenario & hasil pengujian aplikasi
└── artifacts/
    ├── model_housing.pkl        # Pipeline (preprocessing + model) ~477 KB
    └── metadata.json            # Metrik & versi library saat pelatihan
```

> Statistik lengkap dataset (deskriptif, korelasi, outlier, skewness) ada di
> **[INFORMASI_DATASET.md](INFORMASI_DATASET.md)**.

## Cara Menjalankan

### 1. Pasang dependensi

```bash
pip install -r requirements.txt
```

### 2. (Opsional) Latih ulang model

Model sudah tersedia di `artifacts/model_housing.pkl`. Latih ulang hanya jika
ingin mereproduksi hasil:

```bash
python train_model.py
```

### 3. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di <http://localhost:8501>.

## Fitur Aplikasi

- **6 input numerik** (`st.number_input`) sesuai atribut saat pemodelan
- **Caching** model menggunakan `@st.cache_resource`
- **Validasi input**: rentang tiap atribut + aturan logika (kamar/penghuni > 0)
- **Penanganan error**:
  - File model tidak ditemukan → pesan error jelas + saran
  - File model rusak / tidak kompatibel → pesan error + saran latih ulang
  - Prediksi gagal → pesan error `TypeError`/`ValueError`
- **Peringatan** bila input berada di luar sebaran wajar data latih
- **Informasi model** di sidebar: algoritma, dataset, metrik evaluasi, versi library
- **Visualisasi**: grafik batang atribut masukan + peta posisi geografis
- **Nilai mentah** `MedHouseVal` beserta konversi ke USD

## Catatan

- Prediksi bersifat **estimasi** berdasarkan pola data latih, bukan jaminan harga.
- Target dibatasi pada 5,0 (≈ $500.000) mengikuti dataset asli; nilai prediksi
  di atasnya dipotong ke batas atas dan diberi peringatan.
