"""Pelatihan SVM, pencarian parameter (cross-validation), dan evaluasi akhir."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .evaluation import evaluate, plot_confusion, report_frame
from .features import FEATURE_SETS
from .svm import BoundedSVC


def build_pipeline(columns: list[int]) -> Pipeline:
    """Pipeline pencarian parameter: pilih kolom fitur -> standardisasi -> SVM.

    Standardisasi dipelajari hanya dari data yang dipakai ``fit`` (data latih).
    """
    return Pipeline([
        ("select", ColumnTransformer([("cols", "passthrough", columns)], remainder="drop")),
        ("scale", StandardScaler()),
        ("svm", BoundedSVC(random_state=C.RANDOM_STATE)),
    ])


def build_final_pipeline(columns: list[int], svm_params: dict) -> Pipeline:
    """Pipeline akhir: SVM dibungkus kalibrasi sigmoid (Platt) agar menghasilkan peluang.

    Dipakai juga oleh aplikasi, sehingga foto baru melewati langkah identik dengan data latih.
    """
    svc = BoundedSVC(random_state=C.RANDOM_STATE, **svm_params)
    calibrated = CalibratedClassifierCV(svc, method="sigmoid", cv=C.CV_FOLDS, ensemble=False)
    return Pipeline([
        ("select", ColumnTransformer([("cols", "passthrough", columns)], remainder="drop")),
        ("scale", StandardScaler()),
        ("svm", calibrated),
    ])


def param_grid(quick: bool = False) -> list[dict]:
    """Ruang pencarian Tabel 3.4 proposal (atau versi ringkas bila quick)."""
    Cs = [1, 10] if quick else [0.1, 1, 10, 100]
    gammas = ["scale"] if quick else ["scale", 0.01, 0.1]
    cw = [None, "balanced"]
    return [
        {"svm__kernel": ["linear"], "svm__C": Cs, "svm__class_weight": cw},
        {"svm__kernel": ["rbf"], "svm__C": Cs, "svm__gamma": gammas, "svm__class_weight": cw},
    ]


def predict_with_proba(pipe: Pipeline, X) -> tuple[np.ndarray, np.ndarray]:
    """Prediksi = argmax peluang terkalibrasi (sama persis dengan yang ditampilkan aplikasi)."""
    proba = pipe.predict_proba(X)
    pred = pipe.classes_[proba.argmax(axis=1)]
    return pred, proba


def _clean_params(params: dict) -> dict:
    return {k.replace("svm__", ""): v for k, v in params.items()}


def run_training(manifest_path, features_path, model_out, reports_dir, data_root=None,
                 quick: bool = False, n_jobs: int = -1, log=print) -> dict:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest["use"].isin(["train", "test"])].set_index("rel_path")
    feats = np.load(features_path, allow_pickle=False)
    row = {p: i for i, p in enumerate(feats["rel_path"])}
    order = [row[p] for p in manifest.index]
    X = {False: feats["X_plain"][order], True: feats["X_blur"][order]}
    y = manifest["label"].to_numpy()
    use = manifest["use"].to_numpy()
    tr, te = use == "train", use == "test"
    y_tr, y_te = y[tr], y[te]
    log(f"Data latih: {tr.sum()} | data uji: {te.sum()}")

    # ---------- 1) Pencarian parameter: cross-validation 5 lipatan berstrata, F1 makro
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    grid = param_grid(quick)
    cv_frames, best = [], {}
    t0 = time.time()
    for fs_name, cols in FEATURE_SETS.items():
        for blur in (False, True):
            gs = GridSearchCV(build_pipeline(cols), grid, scoring="f1_macro", cv=cv,
                              n_jobs=n_jobs, refit=False)
            gs.fit(X[blur][tr], y_tr)
            res = pd.DataFrame(gs.cv_results_)
            res.insert(0, "feature_set", fs_name)
            res.insert(1, "blur", blur)
            cv_frames.append(res)
            log(f"  [{fs_name:14s} blur={blur!s:5}] CV F1 makro terbaik = {gs.best_score_:.4f} "
                f"{_clean_params(gs.best_params_)}  ({time.time() - t0:.0f} dtk)")
            cur = best.get(fs_name)
            if cur is None or gs.best_score_ > cur["cv_f1_macro"]:
                best[fs_name] = {"blur": blur, "params": gs.best_params_,
                                 "cv_f1_macro": float(gs.best_score_)}
    cv_all = pd.concat(cv_frames, ignore_index=True)
    keep = ["feature_set", "blur", "rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time", "params"]
    cv_all[keep].to_csv(reports_dir / "cv_results_all.csv", index=False)

    # ---------- 2) Tiap himpunan fitur: latih ulang pada seluruh data latih, uji satu kali
    rows, fitted = [], {}
    for fs_name, cfg in best.items():
        pipe = build_final_pipeline(FEATURE_SETS[fs_name], _clean_params(cfg["params"]))
        pipe.fit(X[cfg["blur"]][tr], y_tr)
        pred, _ = predict_with_proba(pipe, X[cfg["blur"]][te])
        m = evaluate(y_te, pred)
        rows.append({"model": f"SVM - fitur {fs_name}", "feature_set": fs_name, "blur": cfg["blur"],
                     **_clean_params(cfg["params"]), "cv_f1_macro": cfg["cv_f1_macro"],
                     **{f"test_{k}": v for k, v in m.items()}})
        fitted[fs_name] = (pipe, pred, m)

    # ---------- 3) Pembanding: DummyClassifier (kelas mayoritas)
    dummy = DummyClassifier(strategy="most_frequent").fit(X[False][tr], y_tr)
    m = evaluate(y_te, dummy.predict(X[False][te]))
    rows.append({"model": "DummyClassifier (kelas mayoritas)", **{f"test_{k}": v for k, v in m.items()}})

    # ---------- 4) Pembanding CNN pralatih (opsional; dibuat oleh scripts/04_cnn_baseline.py)
    cnn_path = reports_dir / "cnn_baseline.json"
    if cnn_path.exists():
        cnn = json.loads(cnn_path.read_text())
        rows.append({"model": cnn.get("model", "SVM - fitur CNN pralatih"),
                     **{f"test_{k}": v for k, v in cnn["test"].items()}})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(reports_dir / "perbandingan_fitur.csv", index=False)

    # ---------- 5) Model akhir dipilih HANYA dari skor cross-validation (bukan dari data uji)
    final_name = max(best, key=lambda k: best[k]["cv_f1_macro"])
    pipe, pred, metrics = fitted[final_name]
    cfg = best[final_name]
    _, proba = predict_with_proba(pipe, X[cfg["blur"]][te])

    plot_confusion(y_te, pred, reports_dir / "confusion_matrix.png",
                   f"Confusion matrix - SVM fitur {final_name} (data uji)")
    report_frame(y_te, pred).to_csv(reports_dir / "classification_report.csv")

    errs = pd.DataFrame({
        "rel_path": manifest.index[te], "benar": y_te, "prediksi": pred,
        "keyakinan": proba.max(axis=1),
    })
    errs = errs[errs["benar"] != errs["prediksi"]].copy()
    errs["selisih_kelas"] = (errs["benar"] - errs["prediksi"]).abs()
    errs["nama_benar"] = errs["benar"].map(dict(enumerate(C.CLASS_NAMES)))
    errs["nama_prediksi"] = errs["prediksi"].map(dict(enumerate(C.CLASS_NAMES)))
    errs.sort_values("keyakinan", ascending=False).to_csv(reports_dir / "salah_prediksi.csv", index=False)

    bundle = {
        "pipeline": pipe,
        "class_names": C.CLASS_NAMES,
        "feature_set": final_name,
        "blur": cfg["blur"],
        "params": _clean_params(cfg["params"]),
        "cv_f1_macro": cfg["cv_f1_macro"],
        "test_metrics": metrics,
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, model_out)
    (reports_dir / "metrics_final.json").write_text(json.dumps({
        k: v for k, v in bundle.items() if k != "pipeline"}, indent=2, ensure_ascii=False, default=str))
    log(f"\nModel akhir: SVM fitur '{final_name}' {bundle['params']} blur={cfg['blur']}")
    log(f"Data uji -> accuracy {metrics['accuracy']:.4f} | F1 makro {metrics['f1_macro']:.4f} | "
        f"MAE ordinal {metrics['mae_ordinal']:.3f} | kesalahan ke kelas bersebelahan "
        f"{metrics['adjacent_error_ratio']:.1%}")
    log(f"Model tersimpan di {model_out}")
    return bundle
