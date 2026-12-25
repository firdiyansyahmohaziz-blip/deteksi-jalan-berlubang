import cv2
import numpy as np
import pandas as pd
import streamlit as st
from skimage.feature import graycomatrix, graycoprops
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Konfigurasi K2 (sama dengan notebook)


@st.cache_resource
def latih_model():
    df = pd.read_csv("fitur_latih_k2.csv")
    kolom = [c for c in df.columns if c not in ("Nama File", "Label")]
    model = make_pipeline(StandardScaler(),
                          KNeighborsClassifier(n_neighbors=3, weights="distance"))
    model.fit(df[kolom], df["Label"])
    return model, kolom


def proses(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    halus = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(halus, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k_open)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, k_close)

    glcm = graycomatrix(halus // 16, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=16, symmetric=True, normed=True)
    fitur = {f"GLCM_{p.title()}": float(graycoprops(glcm, p).mean())
             for p in ("contrast", "homogeneity", "energy", "correlation")}

    tinggi, lebar = closing.shape
    luas = tinggi * lebar
    kontur, _ = cv2.findContours(closing.copy(), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
    kandidat = [c for c in kontur
                if 0.0005 * luas <= cv2.contourArea(c) <= 0.35 * luas]
    area = keliling = bulat = rasio = 0.0
    if kandidat:
        utama = max(kandidat, key=cv2.contourArea)
        a = cv2.contourArea(utama)
        p = cv2.arcLength(utama, True)
        _, _, w, h = cv2.boundingRect(utama)
        area = a / luas
        keliling = p / (2 * (tinggi + lebar))
        bulat = 4 * np.pi * a / p ** 2 if p > 0 else 0.0
        rasio = w / h if h > 0 else 0.0
    fitur.update(Shape_Area=area, Shape_Perimeter=keliling,
                 Shape_Circularity=bulat, Shape_AspectRatio=rasio)

    tahapan = {"Grayscale": gray, "Gaussian 5x5": halus, "Otsu": otsu,
               "Opening 5x5": opening, "Closing 7x7": closing}
    return fitur, tahapan


st.set_page_config(page_title="Deteksi Jalan Berlubang", page_icon="🛣️")
st.title("Deteksi Jalan Berlubang")
st.subheader("Sistem Identifikasi Kondisi Jalan Berbasis Pengolahan Citra Digital")
st.write(
    "Aplikasi ini dirancang untuk membantu mengidentifikasi kondisi permukaan "
    "jalan berdasarkan citra digital. Proses identifikasi dilakukan melalui "
    "ekstraksi fitur tekstur menggunakan Gray Level Co-occurrence Matrix (GLCM), "
    "fitur bentuk, serta klasifikasi menggunakan algoritma K-Nearest Neighbors (KNN)."
)
st.caption("Prototipe tugas kuliah, dilatih dari 10 citra saja, jadi hasilnya bisa keliru.")

berkas = st.file_uploader("Unggah foto jalan", type=["jpg", "jpeg", "png", "bmp", "webp"])

st.markdown("""
#### Bagaimana cara menggunakan aplikasi?
1. Siapkan foto permukaan jalan yang ingin diperiksa.
2. Unggah gambar melalui tombol **Upload** di atas.
3. Tunggu sistem melakukan proses pengolahan citra dan ekstraksi fitur.
4. Lihat hasil klasifikasi untuk mengetahui kondisi jalan.

Gunakan gambar jalan dengan pencahayaan dan fokus yang cukup agar karakteristik permukaan jalan dapat terlihat dengan jelas.
""")

if berkas:
    bgr = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Gambar tidak dapat dibaca.")
        st.stop()
    model, kolom = latih_model()
    fitur, tahapan = proses(bgr)
    X = pd.DataFrame([fitur])[kolom]
    st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if model.predict(X)[0] == 1:
        st.error("Hasil: Jalan Berlubang")
    else:
        st.success("Hasil: Jalan Tidak Berlubang")
    with st.expander("Lihat tahapan pengolahan dan fitur"):
        for nama, gambar in tahapan.items():
            st.image(gambar, caption=nama)
        st.text(X.T.to_string(header=False))
