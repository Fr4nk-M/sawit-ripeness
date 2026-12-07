"""Tahap 6-9: pencarian parameter SVM (CV 5 lipatan), evaluasi data uji, simpan model.

Contoh:
    python scripts/03_train_evaluate.py            # ruang pencarian penuh (Tabel 3.4)
    python scripts/03_train_evaluate.py --quick    # ruang pencarian ringkas bila terlalu lama
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sawit.training import run_training


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--features", default=str(ROOT / "data" / "features.npz"))
    ap.add_argument("--model-out", default=str(ROOT / "models" / "sawit_svm.joblib"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--quick", action="store_true", help="ruang pencarian ringkas (C 1,10; gamma scale)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    run_training(a.manifest, a.features, a.model_out, a.reports_dir, quick=a.quick, n_jobs=a.n_jobs)


if __name__ == "__main__":
    main()
