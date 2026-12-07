# Klasifikasi Tingkat Kematangan Buah Kelapa Sawit

Berbasis citra menggunakan **fitur warna (HSV), tekstur (GLCM + LBP), dan Support Vector Machine**.
Project mata kuliah Pengenalan Pola, Kelompok 1 – PSIK 24A, Universitas Negeri Medan.

Kode ini mengimplementasikan rancangan pada proposal: 5 kelas ordinal (Mentah, Setengah Matang, Matang,
Terlalu Matang, Busuk), 64 fitur, SVM dengan grid search + cross-validation 5 lipatan, evaluasi lengkap
(termasuk MAE ordinal), dan aplikasi web Streamlit.

## 1. Instalasi

```powershell
# Windows (disarankan Python 3.12)
py -3.12 -m venv venv312
venv312\Scripts\activate
pip install -r requirements.txt
streamlit run app.py        # model sudah termasuk di models/, dataset tidak diperlukan untuk menjalankan aplikasi
```

Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
Versi scikit-learn dikunci `==1.9.1` karena model dilatih dengan versi itu.

## 2. Unduh dataset

Kamal et al. (2024), *An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading*
(Mendeley Data, DOI [10.17632/424y96m6sw.1](https://doi.org/10.17632/424y96m6sw.1), CC BY 4.0).
Unduh lalu ekstrak, misalnya ke `~/dataset_sawit`. Struktur folder dataset belum diketahui saat kode ini
ditulis, jadi pemindai dibuat fleksibel: kelas dibaca dari **nama folder mana pun** di jalur berkas
(`Immature`, `Partially ripe`, `Fully ripe`, `Overripe`, `Decayed`, atau padanan Indonesia), dan folder
`train`/`val`/`test` (bila ada) dipakai sebagai pembagian bawaan.

Untuk dataset ini (folder `Images/0Immature … 4Decayed` + `Train_val_test_split/{Training,Validation,Testing}.txt`)
semuanya dikenali otomatis; cukup `--data-root` mengarah ke folder `Dataset`.

Bila nama folder tidak dikenali, langkah 1 akan berhenti dengan pesan yang menyebut nama folder yang ditemukan.
Pilih salah satu: `--class-map '{"nama_folder": 0, ...}'` (0 = Mentah … 4 = Busuk) atau
`--labels-csv labels.csv` (kolom `filename,label[,split]`, label nama kelas atau angka 1–5).

## 3. Jalankan alur project

```bash
# 1) Periksa dataset: berkas rusak, duplikat, jumlah per kelas, penentuan data latih/uji
python scripts/01_explore_dataset.py --data-root ~/dataset_sawit

# 2) Ekstraksi 64 fitur (tanpa dan dengan Gaussian blur)
python scripts/02_extract_features.py --data-root ~/dataset_sawit

# (opsional) pembanding fitur CNN pralatih; jalankan SEBELUM langkah 3 agar masuk tabel perbandingan
python scripts/04_cnn_baseline.py --data-root ~/dataset_sawit

# 3) Grid search SVM, evaluasi data uji, simpan model + laporan
python scripts/03_train_evaluate.py            # ruang pencarian penuh (Tabel 3.4)
python scripts/03_train_evaluate.py --quick    # ringkas, bila komputer lambat

# 4) Aplikasi web
streamlit run app.py
```

Estimasi waktu langkah 3 (ruang pencarian penuh, ~3.800 data latih): sekitar 25 menit di 2 core,
beberapa menit di laptop 8 core. Langkah 2 bergantung pada resolusi gambar; dijalankan paralel.

## 4. Hasil yang dihasilkan

| Berkas | Isi |
|---|---|
| `models/sawit_svm.joblib` | Pipeline terlatih (seleksi fitur → standardisasi → SVM terkalibrasi) + metadata |
| `reports/dataset_summary.json` | Jumlah per kelas (latih/uji), berkas rusak, duplikat, sumber pembagian data |
| `reports/distribusi_kelas.png`, `contoh_per_kelas.png` | Eksplorasi data |
| `reports/perbandingan_fitur.csv` | Warna vs tekstur vs gabungan vs warna tanpa V vs DummyClassifier (vs CNN) |
| `reports/cv_results_all.csv` | Seluruh hasil grid search |
| `reports/confusion_matrix.png`, `classification_report.csv` | Evaluasi model akhir (per kelas + rata-rata makro) |
| `reports/salah_prediksi.csv` | Gambar uji yang salah diprediksi (untuk analisis kesalahan) |
| `reports/metrics_final.json` | Parameter terbaik dan metrik model akhir |

## Hasil pada dataset Kamal et al. (2024)

4.728 gambar (256×256 px): 4.009 latih (train+val), 718 uji; 1 duplikat persis dibuang, tidak ada berkas rusak
dan tidak ada gambar uji yang sangat mirip dengan gambar latih. Model akhir (dipilih dari CV): SVM RBF, C = 10,
gamma = scale, fitur gabungan, tanpa blur.

| Fitur | CV F1 makro | Uji: accuracy | Uji: F1 makro | MAE ordinal |
|---|---|---|---|---|
| Warna | 0,860 | 0,900 | 0,903 | 0,159 |
| Tekstur | 0,628 | 0,642 | 0,545 | 0,557 |
| **Gabungan (model akhir)** | **0,890** | **0,900** | **0,902** | **0,149** |
| Warna tanpa V | 0,801 | 0,831 | 0,827 | 0,233 |
| DummyClassifier | – | 0,313 | 0,095 | 0,935 |

Hasil di atas dihitung dengan menjalankan kode ini (lihat `reports/`). Pembanding CNN pralatih belum dijalankan.
Hanya sekitar 58% kesalahan jatuh ke kelas bersebelahan, jadi sebagian kesalahan melompat jauh
(mis. Matang↔Mentah); ini perlu dibahas pada analisis kesalahan.

## 5. Keputusan desain yang perlu diketahui

- **Model akhir dipilih hanya dari skor cross-validation** (F1 makro) pada data latih. Data uji dipakai
  satu kali per konfigurasi untuk membuat tabel perbandingan fitur, tidak untuk memilih model.
- **Data latih = `train` + `val` bawaan dataset** (validasi ditangani cross-validation). Bila dataset tidak
  punya folder `test`, data dibagi berstrata 80:20 dengan `random_state=42`.
- **Pemeriksaan kebocoran data (Tabel 3.2):** berkas rusak dibuang; duplikat persis (MD5) disisakan satu;
  gambar uji yang sangat mirip dengan gambar latih (dHash, jarak Hamming ≤ 2) **dibuang dari data uji**.
  Gunakan `--keep-near-duplicates` untuk hanya melaporkan tanpa membuang. Tanpa informasi asal buah,
  foto berbeda dari buah yang sama tetap bisa tersebar di latih dan uji; catat sebagai keterbatasan.
- **Peluang (skor keyakinan):** SVM dibungkus `CalibratedClassifierCV` (sigmoid). Kelas yang dilaporkan
  = kelas dengan peluang tertinggi, sehingga angka evaluasi sama persis dengan yang tampil di aplikasi.
  (`SVC(probability=True)` sudah deprecated di scikit-learn 1.9.)
- **Batas iterasi solver (200.000)** pada `sawit/svm.py`: kernel linear dengan C = 10/100 tidak konvergen
  pada data yang tidak terpisah sempurna dan sangat lambat. Batas ini menjaga grid penuh tetap bisa dijalankan.
- Himpunan fitur yang diuji: `warna` (38), `tekstur` (26), `gabungan` (64), dan `warna_tanpa_V` (20,
  konfigurasi tahan-pencahayaan dari Tabel 3.2). Parameter awal GLCM (32 level keabuan) dan LBP (P=8, R=1)
  bisa diubah di `sawit/config.py`.
- Aplikasi menolak foto dengan sisi < 64 px, memberi peringatan bila < 224 px, menandai keyakinan
  < 50% sebagai rendah, dan selalu menampilkan peringatan bahwa hasil hanya perkiraan awal.
  Aplikasi **tidak** mendeteksi apakah foto benar-benar buah sawit (skenario 7 pada Tabel 3.5 hanya
  ditangani lewat peringatan).

## 6. Tes

```bash
pip install pytest
python -m pytest -q tests
```

27 tes memeriksa tata letak 64 fitur, pembacaan nama kelas, pemeriksaan data (rusak/duplikat/kebocoran),
pelatihan end-to-end pada data sintetis, pemilihan model dari CV, validasi unggahan (skenario 1–4, 6, 7
Tabel 3.5), dan aplikasi Streamlit (`AppTest`). Dataset sintetis dibuat oleh
`scripts/make_synthetic_dataset.py`; **angka akurasinya tidak bermakna ilmiah**, hanya untuk memastikan
alur berjalan.

## Tampilan

Latar halaman ada di `static/bg.jpg` (dilayani Streamlit lewat `enableStaticServing` di `.streamlit/config.toml`);
CSS dan ikon ada di `sawit/ui.py`. Ganti `static/bg.jpg` untuk mengubah latar.

## Struktur

```
app.py                      aplikasi Streamlit
sawit/                      config, data, features, svm, training, evaluation, inference
scripts/01..04_*.py         langkah-langkah project; make_synthetic_dataset.py untuk uji
tests/test_pipeline.py
data/ models/ reports/      keluaran (diisi saat menjalankan)
```

## Referensi dataset

Kamal, I. M., et al. (2024). *An ordinal dataset for ripeness level classification in oil palm fruit
quality grading* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/424y96m6sw.1
