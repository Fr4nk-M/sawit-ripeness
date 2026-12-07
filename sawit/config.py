"""Konfigurasi bersama untuk seluruh tahapan project (pelatihan sampai aplikasi)."""

IMAGE_SIZE = 224          # ukuran citra setelah resize (proposal 2.5)
RANDOM_STATE = 42         # agar hasil dapat diulang
CV_FOLDS = 5              # cross-validation berstrata 5 lipatan

# Urutan kelas ordinal 1..5 (indeks 0..4), sesuai Tabel 2.1 proposal
CLASS_NAMES = ["Mentah", "Setengah Matang", "Matang", "Terlalu Matang", "Busuk"]
CLASS_NAMES_EN = ["Immature", "Partially ripe", "Fully ripe", "Overripe", "Decayed"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Parameter fitur (Tabel 3.3 proposal)
HUE_BINS, SAT_BINS, VAL_BINS = 16, 8, 8
GLCM_LEVELS = 32          # kuantisasi keabuan sebelum GLCM (256/32 = 8 tingkat per bin)
GLCM_DISTANCE = 1
LBP_POINTS, LBP_RADIUS = 8, 1   # LBP seragam -> P + 2 = 10 bin

# Nilai ambang aplikasi
APP_MIN_SIDE = 64          # sisi terpendek (px) di bawah ini ditolak
APP_RECOMMENDED_SIDE = 224
APP_LOW_CONFIDENCE = 0.50  # skor keyakinan di bawah ini ditandai rendah
