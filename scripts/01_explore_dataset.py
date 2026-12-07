"""Tahap 1-2: pindai dataset, periksa berkas rusak/duplikat, hitung jumlah per kelas.

Contoh:
    python scripts/01_explore_dataset.py --data-root /path/ke/dataset
Keluaran:
    data/manifest.csv, reports/dataset_summary.json,
    reports/distribusi_kelas.png, reports/contoh_per_kelas.png
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sawit import config as C
from sawit.data import assign_use, inspect_files, save_summary, scan_dataset
from sawit.features import read_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="folder dataset hasil unduhan/ekstrak")
    ap.add_argument("--labels-csv", help="CSV opsional: filename,label[,split]")
    ap.add_argument("--class-map", help='JSON opsional {"nama_folder": 0-4}, mis. \'{"kelas_a": 0}\'')
    ap.add_argument("--split-dir", help="folder berisi Training.txt/Validation.txt/Testing.txt (otomatis dicari bila kosong)")
    ap.add_argument("--near-threshold", type=int, default=2, help="jarak Hamming dHash untuk 'sangat mirip'")
    ap.add_argument("--keep-near-duplicates", action="store_true",
                    help="jangan buang gambar uji yang sangat mirip dengan gambar latih (hanya dilaporkan)")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()

    class_map = json.loads(a.class_map) if a.class_map else None
    df = scan_dataset(a.data_root, a.labels_csv, class_map, a.split_dir)
    print(f"Ditemukan {len(df)} gambar berlabel. Memeriksa berkas ...")
    df = inspect_files(df, a.data_root, a.n_jobs)
    df, summary = assign_use(df, near_threshold=a.near_threshold, drop_near=not a.keep_near_duplicates)

    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    Path(a.reports_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out_dir) / "manifest.csv", index=False)
    save_summary(summary, Path(a.reports_dir) / "dataset_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Distribusi kelas (data latih vs uji)
    used = df[df["use"].isin(["train", "test"])]
    counts = used.groupby(["label", "use"]).size().unstack(fill_value=0).reindex(range(5), fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(5)
    ax.bar(x - 0.2, counts.get("train", 0), 0.4, label="latih")
    ax.bar(x + 0.2, counts.get("test", 0), 0.4, label="uji")
    ax.set_xticks(x, C.CLASS_NAMES, rotation=20)
    ax.set_ylabel("Jumlah gambar")
    ax.set_title("Distribusi kelas")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(a.reports_dir) / "distribusi_kelas.png", dpi=150)
    plt.close(fig)

    # Contoh gambar tiap kelas
    rng = np.random.default_rng(C.RANDOM_STATE)
    fig, axes = plt.subplots(5, 4, figsize=(10, 12))
    for k in range(5):
        pool = used[used["label"] == k]["rel_path"].to_numpy()
        pick = rng.choice(pool, size=min(4, len(pool)), replace=False) if len(pool) else []
        for j in range(4):
            ax = axes[k, j]
            ax.axis("off")
            if j < len(pick):
                img = read_image(Path(a.data_root) / pick[j])
                if img is not None:
                    ax.imshow(img[..., ::-1])
            if j == 0:
                ax.set_title(C.CLASS_NAMES[k], loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(a.reports_dir) / "contoh_per_kelas.png", dpi=110)
    plt.close(fig)
    print(f"\nManifest: {Path(a.out_dir) / 'manifest.csv'}\nLaporan : {a.reports_dir}")


if __name__ == "__main__":
    main()
