"""(Opsional) Pembanding: fitur CNN pralatih (ResNet50, tanpa fine-tuning) + SVM.

Hanya dipakai sebagai pembanding, sesuai ruang lingkup proposal. Membutuhkan torch & torchvision
dan koneksi internet untuk mengunduh bobot ImageNet saat pertama kali dijalankan.
Keluaran reports/cnn_baseline.json dibaca otomatis oleh 03_train_evaluate.py
(jalankan skrip ini SEBELUM 03 agar masuk ke tabel perbandingan).

Contoh:
    pip install torch torchvision
    python scripts/04_cnn_baseline.py --data-root /path/ke/dataset
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sawit import config as C
from sawit.evaluation import evaluate
from sawit.features import read_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()

    import torch
    from torchvision import models

    weights = models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()          # keluaran = vektor 2048 dimensi
    net.eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    m = pd.read_csv(a.manifest)
    m = m[m["use"].isin(["train", "test"])].reset_index(drop=True)

    import cv2

    def load(rel):
        img = read_image(Path(a.data_root) / rel)
        img = cv2.resize(img, (C.IMAGE_SIZE, C.IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return ((img[..., ::-1].astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)

    feats = []
    with torch.no_grad():
        for i in range(0, len(m), a.batch_size):
            batch = np.stack([load(p) for p in m["rel_path"][i:i + a.batch_size]])
            feats.append(net(torch.from_numpy(batch)).numpy())
            print(f"\r{min(i + a.batch_size, len(m))}/{len(m)}", end="")
    X = np.concatenate(feats)
    y = m["label"].to_numpy()
    tr, te = (m["use"] == "train").to_numpy(), (m["use"] == "test").to_numpy()

    cv = StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE)
    gs = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="linear", random_state=C.RANDOM_STATE)),
                      {"svc__C": [0.01, 0.1, 1]}, scoring="f1_macro", cv=cv, n_jobs=a.n_jobs)
    gs.fit(X[tr], y[tr])
    metrics = evaluate(y[te], gs.predict(X[te]))
    out = {"model": "SVM - fitur CNN pralatih (ResNet50)", "best_params": gs.best_params_,
           "cv_f1_macro": gs.best_score_, "test": metrics}
    Path(a.reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.reports_dir) / "cnn_baseline.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nCV F1 makro {gs.best_score_:.4f} | uji: accuracy {metrics['accuracy']:.4f}, F1 makro {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
