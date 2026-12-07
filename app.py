"""Aplikasi web Streamlit: unggah foto buah kelapa sawit -> perkiraan tingkat kematangan.

Tampilan mengikuti rancangan antarmuka pada proposal (Gambar 3.1); lihat sawit/ui.py.
Jalankan:  streamlit run app.py
"""
import os
from html import escape
from pathlib import Path

import cv2
import sklearn
import streamlit as st

from sawit.inference import check_upload, load_bundle, predict
from sawit.ui import (about_card_html, css_block, empty_card_html, eyebrow_html, footer_html, header_html, hero_html,
                      idle_button_css, result_card_html, size_text, upload_label_html)

MODEL_PATH = Path(os.environ.get("SAWIT_MODEL", Path(__file__).parent / "models" / "sawit_svm.joblib"))

st.set_page_config(page_title="Pemeriksa Kematangan Sawit", page_icon="🌴", layout="wide")
st.markdown(css_block(), unsafe_allow_html=True)
st.markdown(header_html(), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model ...")
def get_model(path: str):
    return load_bundle(path)


if not MODEL_PATH.exists():
    st.error(f"Model belum ditemukan di `{MODEL_PATH}`. Jalankan `scripts/03_train_evaluate.py` terlebih dahulu.")
    st.stop()

bundle = get_model(str(MODEL_PATH))
if bundle.get("sklearn_version") != sklearn.__version__:
    st.warning(f"Model dilatih dengan scikit-learn {bundle.get('sklearn_version')}, sedangkan yang terpasang "
               f"{sklearn.__version__}. Bila hasil aneh, samakan versinya (lihat requirements.txt).")

# nomor uploader: dinaikkan oleh tombol Hapus supaya kotak unggah kembali kosong
st.session_state.setdefault("uploader_n", 0)


def clear_upload():
    st.session_state["uploader_n"] += 1
    st.session_state.pop("result", None)


left, right = st.columns([1.4, 1], gap="large")

with left:
    st.markdown(eyebrow_html(), unsafe_allow_html=True)
    st.title("Periksa Kematangan Sawit")
    st.markdown(hero_html(bundle), unsafe_allow_html=True)

    with st.container(key="card_upload"):
        st.markdown(upload_label_html(), unsafe_allow_html=True)
        # type=None: semua berkas diterima lalu divalidasi sendiri agar pesan galatnya jelas (skenario 2-4 Tabel 3.5)
        uploaded = st.file_uploader("Foto buah sawit", type=None, label_visibility="collapsed",
                                    key=f"uploader_{st.session_state['uploader_n']}")
        check = None
        if uploaded is not None:
            data = uploaded.getvalue()
            check = check_upload(uploaded.name, data)
            if check.ok:
                st.image(cv2.cvtColor(check.image, cv2.COLOR_BGR2RGB), width="stretch")

        messages = st.container()          # tempat pesan validasi, diisi setelah tombol diproses

        c_info, c_clear, c_go = st.columns([3.4, 1, 1.65], gap="small", vertical_alignment="center")
        if uploaded is None or not check.ok:
            st.markdown(idle_button_css(), unsafe_allow_html=True)

        with c_clear:
            st.button("Hapus", key="btn_clear", on_click=clear_upload, icon=":material/delete:")
        with c_go:
            go = st.button("Klasifikasi", key="btn_classify", type="primary", icon=":material/search:")

        if go:
            if uploaded is None:
                with messages:
                    st.warning("Belum ada foto. Unggah foto buah terlebih dahulu.")
            elif not check.ok:
                pass                                                   # galatnya sudah ditampilkan di bawah
            else:
                with st.spinner("Memproses ..."):
                    st.session_state["result"] = {"file_id": uploaded.file_id, "res": predict(bundle, check.image)}

        with messages:
            if check is not None:
                if check.ok:
                    for w in check.warnings:
                        st.warning(w)
                else:
                    for e in check.errors:
                        st.error(e)
                    if go:
                        st.error("Foto tidak dapat diproses. Perbaiki masalah di atas lalu unggah ulang.")

        with c_info:
            if uploaded is None:
                status = "Belum ada foto · JPG atau PNG"
            elif check.ok:
                status = f"{uploaded.name} · {size_text(uploaded.size)}"
            else:
                status = "Berkas ditolak · JPG atau PNG"
            st.markdown(f'<div class="sw-status">{escape(status)}</div>', unsafe_allow_html=True)

with right:
    stored = st.session_state.get("result")
    show = stored is not None and uploaded is not None and stored["file_id"] == uploaded.file_id
    if show:
        st.markdown(result_card_html(stored["res"], bundle["class_names"]), unsafe_allow_html=True)
    else:
        st.markdown(empty_card_html(), unsafe_allow_html=True)
    st.markdown(about_card_html(bundle), unsafe_allow_html=True)

st.markdown(footer_html(), unsafe_allow_html=True)
