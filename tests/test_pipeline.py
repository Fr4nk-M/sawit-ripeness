"""Tes otomatis: fitur, pemindaian data, pelatihan end-to-end (data sintetis), validasi aplikasi."""
import subprocess
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sawit import config as C
from sawit.data import assign_use, inspect_files, normalize_class, scan_dataset
from sawit.evaluation import ordinal_metrics
from sawit.features import FEATURE_SETS, N_FEATURES, extract_features, feature_names
from sawit.inference import check_upload, load_bundle, predict
from sawit.training import run_training


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_dataset.py"),
                    "--out", str(out), "--per-class", "12", "--with-defects"], check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def trained(synthetic, tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    df = scan_dataset(synthetic)
    df = inspect_files(df, synthetic, n_jobs=1)
    df, summary = assign_use(df)
    df.to_csv(work / "manifest.csv", index=False)
    m = df[df["use"].isin(["train", "test"])].reset_index(drop=True)
    X = {b: np.stack([extract_features(cv2.imread(str(synthetic / p)), blur=b) for p in m["rel_path"]])
         for b in (False, True)}
    np.savez(work / "features.npz", X_plain=X[False], X_blur=X[True], rel_path=m["rel_path"].to_numpy(dtype=str))
    bundle = run_training(work / "manifest.csv", work / "features.npz", work / "model.joblib",
                          work / "reports", quick=True, n_jobs=1, log=lambda *_: None)
    return work, summary, bundle


# ---------------- fitur
def test_feature_vector_layout():
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    f = extract_features(img)
    assert f.shape == (64,) and N_FEATURES == 64 == len(feature_names())
    assert len(FEATURE_SETS["warna"]) == 38 and len(FEATURE_SETS["tekstur"]) == 26
    assert len(FEATURE_SETS["gabungan"]) == 64
    assert set(FEATURE_SETS["warna_tanpa_V"]).isdisjoint(range(24, 32))  # tanpa histogram V
    assert np.allclose(f[:16].sum(), 1) and np.allclose(f[16:24].sum(), 1) and np.allclose(f[24:32].sum(), 1)
    assert np.allclose(f[54:64].sum(), 1)  # histogram LBP ternormalisasi
    assert np.array_equal(f, extract_features(img))  # deterministik


def test_constant_image_has_no_nan():
    f = extract_features(np.full((50, 50, 3), 128, np.uint8))
    assert np.isfinite(f).all()


# ---------------- data
@pytest.mark.parametrize("text,idx", [
    ("Immature", 0), ("unripe", 0), ("Mentah", 0), ("1_immature", 0),
    ("Partially ripe", 1), ("partially_ripe", 1), ("Setengah Matang", 1),
    ("Fully ripe", 2), ("Ripe", 2), ("Matang", 2),
    ("Overripe", 3), ("Terlalu Matang", 3),
    ("Decayed", 4), ("Busuk", 4), ("train", None), ("images", None),
])
def test_normalize_class(text, idx):
    assert normalize_class(text) == idx


def test_scan_and_data_checks(trained):
    _, s, _ = trained
    assert s["corrupt"] == 1                      # rusak.jpg
    assert s["duplicate_exact_dropped"] == 1      # salinan_persis.jpg
    assert s["near_duplicate_dropped"] == 1       # kembar_train.jpg di data uji
    assert "bawaan" in s["split_source"]
    assert set(s["per_class_train"]) == set(C.CLASS_NAMES)


def test_no_split_folders_uses_stratified_80_20(tmp_path):
    for k, name in enumerate(C.CLASS_NAMES_EN):
        d = tmp_path / name
        d.mkdir()
        for i in range(10):
            cv2.imwrite(str(d / f"{i}.png"), np.random.default_rng(k * 100 + i).integers(0, 255, (80, 80, 3), dtype=np.uint8))
    df, s = assign_use(inspect_files(scan_dataset(tmp_path), tmp_path, n_jobs=1))
    assert s["n_train"] == 40 and s["n_test"] == 10 and "80:20" in s["split_source"]
    assert df[df["use"] == "test"]["label"].value_counts().eq(2).all()


def test_unrecognised_folders_raise(tmp_path):
    (tmp_path / "abc").mkdir()
    cv2.imwrite(str(tmp_path / "abc" / "x.jpg"), np.zeros((80, 80, 3), np.uint8))
    with pytest.raises(ValueError, match="class-map"):
        scan_dataset(tmp_path)


def test_ordinal_metrics():
    m = ordinal_metrics([0, 1, 2, 4], [0, 2, 0, 4])   # selisih 0,1,2,0
    assert m["mae_ordinal"] == pytest.approx(0.75)
    assert m["n_errors"] == 2 and m["adjacent_error_ratio"] == pytest.approx(0.5)


# ---------------- pelatihan end-to-end
def test_training_outputs_and_model_selection(trained):
    work, _, bundle = trained
    assert (work / "model.joblib").exists()
    for f in ("confusion_matrix.png", "classification_report.csv", "perbandingan_fitur.csv", "cv_results_all.csv"):
        assert (work / "reports" / f).exists()
    comp = pd.read_csv(work / "reports" / "perbandingan_fitur.csv")
    assert {"warna", "tekstur", "gabungan", "warna_tanpa_V"} <= set(comp["feature_set"].dropna())
    assert comp["model"].str.contains("Dummy").any()
    dummy_acc = comp[comp["model"].str.contains("Dummy")]["test_accuracy"].iloc[0]
    assert bundle["test_metrics"]["accuracy"] > dummy_acc + 0.3   # jauh di atas menebak kelas mayoritas
    # model akhir dipilih dari skor CV tertinggi, bukan dari data uji
    best_cv = comp.dropna(subset=["cv_f1_macro"]).sort_values("cv_f1_macro", ascending=False).iloc[0]
    assert bundle["feature_set"] == best_cv["feature_set"]


# ---------------- inferensi dan validasi aplikasi
def test_predict_matches_probabilities(trained, synthetic):
    work, _, _ = trained
    bundle = load_bundle(work / "model.joblib")
    img = cv2.imread(str(next((synthetic / "test" / "Decayed").glob("*.jpg"))))
    r = predict(bundle, img)
    assert r["label"] in C.CLASS_NAMES and pytest.approx(sum(r["probs"].values())) == 1.0
    assert r["confidence"] == max(r["probs"].values())
    assert r["label"] == "Busuk"   # kelas sintetis paling mudah dibedakan


def test_check_upload_scenarios(synthetic):
    good = (synthetic / "test" / "Immature").glob("*.jpg")
    path = next(p for p in good if p.name.startswith("test_"))
    ok = check_upload("foto.jpg", path.read_bytes())                   # normal
    assert ok.ok and ok.image is not None
    assert not check_upload("dokumen.pdf", b"%PDF-1.4").ok             # skenario 2: format
    bad = check_upload("rusak.jpg", b"bukan gambar")                   # skenario 3: rusak
    assert not bad.ok and "tidak dapat dibuka" in bad.errors[0]
    assert not check_upload("kosong.png", b"").ok
    tiny = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))[1].tobytes()
    assert not check_upload("kecil.png", tiny).ok                      # skenario 4: terlalu kecil
    low = cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1].tobytes()
    r = check_upload("sedang.png", low)
    assert r.ok and r.warnings                                         # lolos tapi diperingatkan


def test_dark_and_non_fruit_images_do_not_crash(trained):
    work, _, _ = trained
    bundle = load_bundle(work / "model.joblib")
    rng = np.random.default_rng(1)
    for img in (np.zeros((300, 300, 3), np.uint8),                      # skenario 6: gelap
                rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)):   # skenario 7: bukan buah
        r = predict(bundle, img)
        assert 0 <= r["confidence"] <= 1


def test_streamlit_app_smoke(trained, monkeypatch):
    from streamlit.testing.v1 import AppTest
    work, _, _ = trained
    monkeypatch.setenv("SAWIT_MODEL", str(work / "model.joblib"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Periksa Kematangan Sawit" in t.value for t in at.title)
    at.button(key="btn_classify").click().run()                         # skenario 1: tanpa foto
    assert not at.exception
    assert any("Belum ada foto" in w.value for w in at.warning)
