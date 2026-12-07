"""Pemindaian dataset, pemeriksaan berkas rusak/duplikat, dan penentuan pembagian data.

Struktur folder dataset Kamal et al. (2024) belum tercantum di halaman dataset, jadi
pemindai ini fleksibel: label dibaca dari nama folder mana pun di jalur berkas
(mis. ``train/Immature/x.jpg`` atau ``Immature/x.jpg``) atau dari file CSV.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from . import config as C

SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}

# (kata kunci, indeks kelas). Urutan penting: "overripe"/"unripe"/"partially ripe"
# harus dicek sebelum "ripe"/"matang".
_CLASS_RULES = [
    (("partial", "setengah"), 1),
    (("overripe", "terlalumatang", "terlalu"), 3),
    (("immature", "unripe", "mentah"), 0),
    (("decay", "rotten", "busuk"), 4),
    (("fullyripe", "fully", "ripe", "matang", "mature"), 2),
]


def normalize_class(text) -> int | None:
    """Nama kelas (Inggris/Indonesia, bebas huruf besar/kecil & pemisah) -> indeks 0..4."""
    t = re.sub(r"[^a-z]", "", str(text).lower())
    if not t:
        return None
    for keywords, idx in _CLASS_RULES:
        if any(k in t for k in keywords):
            return idx
    return None


def read_split_files(root, split_dir=None) -> dict[str, str]:
    """Baca file pembagian bawaan (Training.txt, Validation.txt, Testing.txt; satu nama berkas per baris).

    Bila split_dir kosong, dicari otomatis folder di bawah root yang berisi Training.txt.
    Mengembalikan {nama_berkas: 'train'|'val'|'test'} (kosong bila tidak ditemukan).
    """
    root = Path(root)
    if split_dir is None:
        hits = list(root.rglob("Training.txt"))
        if not hits:
            return {}
        split_dir = hits[0].parent
    mapping = {}
    for fname, split in (("Training.txt", "train"), ("Validation.txt", "val"), ("Testing.txt", "test")):
        f = Path(split_dir) / fname
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    mapping[Path(line.strip()).name] = split
    return mapping


def scan_dataset(root, labels_csv=None, class_map: dict | None = None, split_dir=None) -> pd.DataFrame:
    """Kembalikan DataFrame: rel_path, label, split (bisa kosong).

    labels_csv: CSV opsional berkolom ``filename,label[,split]`` bila kelas tidak
    tersimpan di nama folder. ``label`` boleh nama kelas atau angka 1-5.
    class_map: dict opsional {nama_folder: indeks 0-4} untuk menimpa tebakan otomatis.
    """
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in C.IMAGE_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"Tidak ada gambar ({', '.join(sorted(C.IMAGE_EXTENSIONS))}) di {root}")

    csv_labels = None
    if labels_csv:
        csv = pd.read_csv(labels_csv)
        csv_labels = {Path(str(r.filename)).name: r for r in csv.itertuples(index=False)}

    class_map = {k.lower(): v for k, v in (class_map or {}).items()}
    split_files = read_split_files(root, split_dir)
    rows, unknown_dirs = [], set()
    for p in files:
        rel = p.relative_to(root)
        parts = rel.parts[:-1]
        label, split = None, None
        if csv_labels is not None:
            r = csv_labels.get(p.name)
            if r is None:
                continue
            raw = str(r.label).strip()
            label = int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= 5 else normalize_class(raw)
            split = SPLIT_ALIASES.get(str(getattr(r, "split", "")).strip().lower())
        else:
            for part in reversed(parts):
                if part.lower() in class_map:
                    label = class_map[part.lower()]
                    break
                label = normalize_class(part) if part.lower() not in SPLIT_ALIASES else None
                if label is not None:
                    break
            for part in parts:
                if part.lower() in SPLIT_ALIASES:
                    split = SPLIT_ALIASES[part.lower()]
            split = split or split_files.get(p.name)
        if label is None:
            unknown_dirs.add(parts[-1] if parts else "(root)")
            continue
        rows.append({"rel_path": rel.as_posix(), "label": label, "split": split})

    if not rows:
        raise ValueError(
            "Label kelas tidak dapat dikenali dari nama folder. Folder yang ditemukan: "
            f"{sorted(unknown_dirs)}. Gunakan --class-map (JSON) atau --labels-csv."
        )
    if unknown_dirs:
        print(f"[peringatan] folder diabaikan (kelas tidak dikenali): {sorted(unknown_dirs)}")
    df = pd.DataFrame(rows)
    df["class_name"] = df["label"].map(dict(enumerate(C.CLASS_NAMES)))
    return df


def _inspect(root: Path, rel_path: str) -> dict:
    path = root / rel_path
    try:
        data = path.read_bytes()
    except OSError:
        return {"ok": False, "md5": "", "dhash": "0" * 16, "width": 0, "height": 0}
    md5 = hashlib.md5(data).hexdigest()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "md5": md5, "dhash": "0" * 16, "width": 0, "height": 0}
    h, w = img.shape[:2]
    small = cv2.cvtColor(cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = int("".join("1" if b else "0" for b in bits), 2)
    return {"ok": True, "md5": md5, "dhash": f"{value:016x}", "width": w, "height": h}


def inspect_files(df: pd.DataFrame, root, n_jobs: int = -1) -> pd.DataFrame:
    root = Path(root)
    info = Parallel(n_jobs=n_jobs)(delayed(_inspect)(root, p) for p in df["rel_path"])
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(info)], axis=1)


def _hamming(a: np.ndarray, b: int) -> np.ndarray:
    x = np.bitwise_xor(a, np.uint64(b))
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def assign_use(df: pd.DataFrame, near_threshold: int = 2, drop_near: bool = True,
               test_size: float = 0.2) -> tuple[pd.DataFrame, dict]:
    """Tentukan kolom ``use`` (train/test/drop) dan ``drop_reason``.

    Aturan (Tabel 3.2 proposal):
      1. berkas rusak -> dibuang.
      2. duplikat persis (MD5): disimpan satu, utamakan salinan data latih; bila label
         berbeda untuk isi yang sama, semua salinan dibuang.
      3. pembagian: pakai split bawaan (train+val = data latih, test = data uji); bila
         tidak ada split uji, bagi berstrata 80:20 (random_state tetap).
      4. gambar uji yang sangat mirip (jarak Hamming dHash <= near_threshold) dengan
         gambar latih dibuang dari data uji agar tidak ada kebocoran.
    """
    df = df.copy()
    df["use"] = ""
    df["drop_reason"] = ""
    df["split"] = df["split"].fillna("")

    df.loc[~df["ok"], ["use", "drop_reason"]] = ["drop", "corrupt"]

    # --- 2. duplikat persis
    ok = df[df["ok"]]
    for _, g in ok.groupby("md5"):
        if len(g) < 2:
            continue
        if g["label"].nunique() > 1:
            df.loc[g.index, ["use", "drop_reason"]] = ["drop", "duplicate_label_conflict"]
            continue
        order = g.assign(_p=(g["split"] == "test").astype(int)).sort_values("_p", kind="stable")
        df.loc[order.index[1:], ["use", "drop_reason"]] = ["drop", "duplicate_exact"]

    alive = df["use"] != "drop"

    # --- 3. pembagian data
    has_test = (df.loc[alive, "split"] == "test").any()
    if has_test:
        df.loc[alive, "use"] = np.where(df.loc[alive, "split"] == "test", "test", "train")
        split_source = "bawaan dataset (train+val = latih, test = uji)"
    else:
        idx = df.index[alive]
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, stratify=df.loc[idx, "label"], random_state=C.RANDOM_STATE)
        df.loc[train_idx, "use"] = "train"
        df.loc[test_idx, "use"] = "test"
        split_source = f"stratified {round((1 - test_size) * 100)}:{round(test_size * 100)}, random_state={C.RANDOM_STATE}"

    # --- 4. kebocoran: gambar uji sangat mirip dengan gambar latih
    hashes = df["dhash"].map(lambda s: int(s, 16)).astype(np.uint64).to_numpy()
    train_h = hashes[(df["use"] == "train").to_numpy()]
    near_found = []
    if len(train_h):
        for i in df.index[df["use"] == "test"]:
            if _hamming(train_h, int(hashes[i])).min() <= near_threshold:
                near_found.append(i)
    if drop_near and near_found:
        df.loc[near_found, ["use", "drop_reason"]] = ["drop", "near_duplicate_of_train"]

    summary = {
        "total_files": int(len(df)),
        "corrupt": int((df["drop_reason"] == "corrupt").sum()),
        "duplicate_exact_dropped": int((df["drop_reason"] == "duplicate_exact").sum()),
        "duplicate_label_conflict_dropped": int((df["drop_reason"] == "duplicate_label_conflict").sum()),
        "near_duplicate_test_vs_train": len(near_found),
        "near_duplicate_dropped": len(near_found) if drop_near else 0,
        "split_source": split_source,
        "n_train": int((df["use"] == "train").sum()),
        "n_test": int((df["use"] == "test").sum()),
        "per_class_train": {C.CLASS_NAMES[k]: int(v) for k, v in
                            df[df["use"] == "train"]["label"].value_counts().sort_index().items()},
        "per_class_test": {C.CLASS_NAMES[k]: int(v) for k, v in
                           df[df["use"] == "test"]["label"].value_counts().sort_index().items()},
        "min_side_px": int(df.loc[df["ok"], ["width", "height"]].min().min()) if df["ok"].any() else 0,
    }
    return df, summary


def save_summary(summary: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
