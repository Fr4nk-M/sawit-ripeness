"""Prapemrosesan citra dan ekstraksi fitur warna (HSV) serta tekstur (GLCM, LBP).

Vektor fitur penuh berisi 64 nilai (Tabel 3.3 proposal):

    [0:16]   histogram Hue (16 bin)
    [16:24]  histogram Saturation (8 bin)
    [24:32]  histogram Value (8 bin)
    [32:35]  rata-rata H, S, V
    [35:38]  simpangan baku H, S, V           -> warna: 32 + 6 = 38 fitur
    [38:54]  GLCM: kontras, homogenitas, energi, korelasi x 4 arah (16)
    [54:64]  histogram LBP seragam (P=8, R=1) -> 10 bin
                                               -> tekstur: 16 + 10 = 26 fitur
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from . import config as C

GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
ANGLE_LABELS = ["0", "45", "90", "135"]


def feature_names() -> list[str]:
    names = [f"hue_bin{i}" for i in range(C.HUE_BINS)]
    names += [f"sat_bin{i}" for i in range(C.SAT_BINS)]
    names += [f"val_bin{i}" for i in range(C.VAL_BINS)]
    names += [f"mean_{c}" for c in "HSV"] + [f"std_{c}" for c in "HSV"]
    names += [f"glcm_{p}_{a}" for p in GLCM_PROPS for a in ANGLE_LABELS]
    names += [f"lbp_bin{i}" for i in range(C.LBP_POINTS + 2)]
    return names


N_FEATURES = len(feature_names())  # 64

_N_HIST = C.HUE_BINS + C.SAT_BINS + C.VAL_BINS          # 32
_COLOR_END = _N_HIST + 6                                  # 38

# Kolom yang dipakai tiap himpunan fitur (Tabel 3.4 proposal)
FEATURE_SETS: dict[str, list[int]] = {
    "warna": list(range(0, _COLOR_END)),
    "tekstur": list(range(_COLOR_END, N_FEATURES)),
    "gabungan": list(range(N_FEATURES)),
    # Konfigurasi tambahan (Tabel 3.2 proposal): warna tanpa komponen kecerahan (V)
    "warna_tanpa_V": (
        list(range(0, C.HUE_BINS + C.SAT_BINS))   # histogram H dan S
        + [_N_HIST + 0, _N_HIST + 1]              # rata-rata H, S
        + [_N_HIST + 3, _N_HIST + 4]              # simpangan baku H, S
    ),
}


def preprocess(bgr: np.ndarray, blur: bool = False, size: int = C.IMAGE_SIZE) -> np.ndarray:
    """Resize ke size x size dan (opsional) Gaussian blur ringan."""
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    img = cv2.resize(bgr, (size, size), interpolation=interp)
    if blur:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


def _hist(channel: np.ndarray, bins: int, upper: int) -> np.ndarray:
    h, _ = np.histogram(channel, bins=bins, range=(0, upper))
    return h / channel.size


def extract_features(bgr: np.ndarray, blur: bool = False) -> np.ndarray:
    """Citra BGR (uint8) -> vektor 64 fitur (float32)."""
    img = preprocess(bgr, blur=blur)

    # --- Warna: HSV (OpenCV: H 0-179, S 0-255, V 0-255)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    color = np.concatenate([
        _hist(h, C.HUE_BINS, 180),
        _hist(s, C.SAT_BINS, 256),
        _hist(v, C.VAL_BINS, 256),
        [h.mean(), s.mean(), v.mean()],
        [h.std(), s.std(), v.std()],
    ])

    # --- Tekstur: GLCM dan LBP pada citra keabuan
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    step = 256 // C.GLCM_LEVELS
    quant = (gray // step).astype(np.uint8)
    glcm = graycomatrix(quant, distances=[C.GLCM_DISTANCE], angles=GLCM_ANGLES,
                        levels=C.GLCM_LEVELS, symmetric=True, normed=True)
    glcm_feats = np.concatenate([graycoprops(glcm, p)[0] for p in GLCM_PROPS])

    lbp = local_binary_pattern(gray, C.LBP_POINTS, C.LBP_RADIUS, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=C.LBP_POINTS + 2, range=(0, C.LBP_POINTS + 2))
    lbp_hist = lbp_hist / lbp.size

    feats = np.concatenate([color, glcm_feats, lbp_hist]).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def read_image(path) -> np.ndarray | None:
    """Baca citra dari disk (BGR). None bila berkas rusak."""
    data = np.fromfile(str(path), dtype=np.uint8)  # aman untuk path berspasi/unicode
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
