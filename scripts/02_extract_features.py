"""Tahap 3-5: prapemrosesan + ekstraksi 64 fitur (warna HSV, tekstur GLCM+LBP).

Fitur dihitung dua kali (tanpa dan dengan Gaussian blur) agar pengaruh penghalusan
dapat diuji sebagai salah satu konfigurasi (Tabel 3.4 proposal).

Contoh:
    python scripts/02_extract_features.py --data-root /path/ke/dataset
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sawit.features import extract_features, read_image


def _one(path):
    img = read_image(path)
    if img is None:
        return None
    return extract_features(img, blur=False), extract_features(img, blur=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "features.npz"))
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()

    m = pd.read_csv(a.manifest)
    m = m[m["use"].isin(["train", "test"])].reset_index(drop=True)
    paths = [Path(a.data_root) / p for p in m["rel_path"]]
    print(f"Mengekstraksi fitur dari {len(paths)} gambar ...")
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(_one)(p) for p in paths)
    bad = [i for i, r in enumerate(res) if r is None]
    if bad:
        raise RuntimeError(f"{len(bad)} berkas gagal dibaca, mis. {m['rel_path'][bad[0]]}. Jalankan ulang 01_explore_dataset.py.")
    X_plain = np.stack([r[0] for r in res])
    X_blur = np.stack([r[1] for r in res])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X_plain=X_plain, X_blur=X_blur, rel_path=m["rel_path"].to_numpy(dtype=str))
    print(f"Selesai {time.time() - t0:.0f} dtk. Bentuk fitur: {X_plain.shape}. Disimpan di {a.out}")


if __name__ == "__main__":
    main()
