"""Buat dataset SINTETIS kecil untuk menguji pipeline (BUKAN data sawit asli).

Gambar berupa elips berwarna di atas latar acak; warna/teksturnya sengaja tumpang tindih
sebagian antarkelas bersebelahan. Angka akurasi pada data ini tidak bermakna ilmiah;
tujuannya hanya memastikan seluruh alur (pemindaian -> fitur -> SVM -> aplikasi) berjalan.
Struktur keluaran: <out>/{train,val,test}/<NamaKelasInggris>/xxx.jpg
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from sawit import config as C

# Warna dasar (BGR) tiap kelas: hijau tua -> hijau/oranye -> oranye-merah -> merah tua -> cokelat gelap
BASE_BGR = [(40, 110, 50), (40, 150, 120), (30, 90, 220), (25, 50, 150), (25, 35, 55)]
ROUGHNESS = [4, 8, 14, 22, 34]   # kekasaran permukaan makin tinggi pada buah busuk


def make_image(rng, label, size=300):
    bg_base = rng.choice([(60, 120, 70), (70, 90, 110), (110, 130, 120)])
    img = np.full((size, size, 3), bg_base, np.float32) + rng.normal(0, 12, (size, size, 3))
    color = np.array(BASE_BGR[label], np.float32) + rng.normal(0, 22, 3)   # tumpang tindih antarkelas
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, (size // 2 + int(rng.integers(-15, 15)), size // 2 + int(rng.integers(-15, 15))),
                (int(rng.integers(85, 120)), int(rng.integers(100, 135))), float(rng.integers(0, 180)),
                0, 360, 255, -1)
    tex = rng.normal(0, ROUGHNESS[label], (size, size, 1)) * 2
    tex = cv2.GaussianBlur(tex.astype(np.float32), (0, 0), 1.2)[..., None] if tex.ndim == 3 else tex
    fruit = color + tex * rng.uniform(0.7, 1.3)
    img = np.where(mask[..., None] > 0, fruit, img)
    img = img * rng.uniform(0.75, 1.2)                                       # variasi pencahayaan
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data_synthetic"))
    ap.add_argument("--per-class", type=int, default=60, help="jumlah gambar latih per kelas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-defects", action="store_true",
                    help="tambahkan 1 berkas rusak, 1 duplikat persis, 1 gambar uji kembar (untuk menguji pemeriksaan data)")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    n = {"train": a.per_class, "val": max(a.per_class // 5, 2), "test": max(a.per_class // 4, 3)}
    first_train = None
    for split, cnt in n.items():
        for k, name in enumerate(C.CLASS_NAMES_EN):
            d = out / split / name.replace(" ", "_")
            d.mkdir(parents=True, exist_ok=True)
            for i in range(cnt):
                p = d / f"{split}_{k}_{i:03d}.jpg"
                img = make_image(rng, k)
                cv2.imwrite(str(p), img)
                if split == "train" and k == 0 and i == 0:
                    first_train = (p, img)
    if a.with_defects:
        (out / "train" / "Immature" / "rusak.jpg").write_bytes(b"bukan gambar")
        (out / "train" / "Immature" / "salinan_persis.jpg").write_bytes(first_train[0].read_bytes())
        cv2.imwrite(str(out / "test" / "Immature" / "kembar_train.jpg"),
                    cv2.GaussianBlur(first_train[1], (3, 3), 0))
    total = sum(1 for _ in out.rglob("*.jpg"))
    print(f"Dataset sintetis dibuat di {out} ({total} berkas)")


if __name__ == "__main__":
    main()
