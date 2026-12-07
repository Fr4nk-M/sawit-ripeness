"""Validasi unggahan dan prediksi untuk aplikasi (dipisah dari UI agar bisa diuji)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np

from . import config as C
from .features import extract_features

SUPPORTED_EXT = {".jpg", ".jpeg", ".png"}


@dataclass
class ImageCheck:
    ok: bool
    image: np.ndarray | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check_upload(filename: str, data: bytes) -> ImageCheck:
    """Validasi berkas unggahan (skenario 2, 3, 4 pada Tabel 3.5 proposal)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXT:
        return ImageCheck(False, errors=[f"Format '{ext or 'tanpa ekstensi'}' tidak didukung. Gunakan JPG atau PNG."])
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        return ImageCheck(False, errors=["Berkas tidak dapat dibuka sebagai gambar (rusak atau bukan gambar)."])
    h, w = img.shape[:2]
    if min(h, w) < C.APP_MIN_SIDE:
        return ImageCheck(False, errors=[
            f"Foto terlalu kecil ({w}x{h} px). Gunakan foto yang lebih jelas (minimal {C.APP_MIN_SIDE} px)."])
    res = ImageCheck(True, image=img)
    if min(h, w) < C.APP_RECOMMENDED_SIDE:
        res.warnings.append(f"Resolusi foto rendah ({w}x{h} px); hasil mungkin kurang akurat.")
    return res


def load_bundle(path) -> dict:
    return joblib.load(path)


def predict(bundle: dict, bgr: np.ndarray) -> dict:
    """Foto (BGR) -> hasil prediksi dengan langkah identik dengan saat pelatihan."""
    feats = extract_features(bgr, blur=bundle["blur"]).reshape(1, -1)
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(feats)[0]
    names = bundle["class_names"]
    probs = {names[int(c)]: float(p) for c, p in zip(pipe.classes_, proba)}
    k = int(np.argmax(proba))
    return {
        "label": names[int(pipe.classes_[k])],
        "class_index": int(pipe.classes_[k]),
        "confidence": float(proba[k]),
        "probs": probs,
        "low_confidence": bool(proba[k] < C.APP_LOW_CONFIDENCE),
    }
