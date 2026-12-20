"""
Tugas Praktikum 10 - Prediksi Harga Rumah California
=====================================================
Aplikasi Streamlit untuk memprediksi median harga rumah (MedHouseVal)
berdasarkan 6 atribut dataset California Housing.

Jalankan:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Konstanta aplikasi
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "artifacts" / "model_housing.pkl"
METADATA_PATH = BASE_DIR / "artifacts" / "metadata.json"

FITUR = ["MedInc", "HouseAge", "AveRooms", "AveOccup", "Latitude", "Longitude"]

# Rentang berdasarkan statistik dataset California Housing.
# Dipakai untuk validasi input sekaligus batas widget.
RENTANG = {
    "MedInc":    (0.5, 15.0, 3.87, "Median pendapatan (10 ribu USD)"),
    "HouseAge":  (1.0, 52.0, 28.0, "Umur rumah (tahun)"),
    "AveRooms":  (0.8, 141.9, 5.4, "Rata-rata kamar per rumah"),
    "AveOccup":  (0.7, 1243.3, 3.1, "Rata-rata penghuni per rumah"),
    "Latitude":  (32.5, 42.0, 35.6, "Lintang (latitude)"),
    "Longitude": (-124.4, -114.3, -119.6, "Bujur (longitude)"),
}

# Rentang data latih yang lebih sempit (persentil 1-99) untuk peringatan.
RENTANG_WAJAR = {
    "MedInc":    (1.2, 8.8),
    "HouseAge":  (5.0, 51.0),
    "AveRooms":  (2.9, 8.2),
    "AveOccup":  (1.9, 4.8),
    "Latitude":  (33.0, 40.6),
    "Longitude": (-123.0, -116.2),
}

st.set_page_config(
    page_title="Prediksi Harga Rumah California",
    page_icon="🏠",
    layout="wide",
)


# --------------------------------------------------------------------------
# Fungsi bantuan
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model ...")
def muat_model(path: str):
    """Memuat pipeline joblib sekali saja lalu menyimpannya di cache."""
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def muat_metadata(path: str) -> dict:
    """Memuat metadata evaluasi model (opsional, untuk panel informasi)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def validasi(nilai: dict[str, float]) -> list[str]:
    """Mengembalikan daftar pesan error bila ada input yang tidak valid."""
    pesan: list[str] = []

    for fitur, isian in nilai.items():
        bawah, atas, _, _ = RENTANG[fitur]
        if not (bawah <= isian <= atas):
            pesan.append(
                f"Nilai **{fitur}** = {isian:,.2f} berada di luar rentang data "
                f"({bawah:,.2f} – {atas:,.2f})."
            )

    # Aturan logika: rumah tidak mungkin punya 0 kamar atau 0 penghuni.
    if nilai["AveRooms"] <= 0:
        pesan.append("**AveRooms** harus lebih besar dari 0.")
    if nilai["AveOccup"] <= 0:
        pesan.append("**AveOccup** harus lebih besar dari 0.")

    return pesan


def luar_rentang_wajar(nilai: dict[str, float]) -> list[str]:
    """Fitur yang nilainya di luar sebaran wajar data latih (bukan error)."""
    return [
        f
        for f, (bawah, atas) in RENTANG_WAJAR.items()
        if not (bawah <= nilai[f] <= atas)
    ]


# --------------------------------------------------------------------------
# Memuat model dengan penanganan error
# --------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(
        f"File model **`{MODEL_PATH.name}`** tidak ditemukan di folder "
        f"`{(MODEL_PATH.parent).name}/`. "
        "Pastikan file model sudah ada, atau jalankan `python train_model.py` "
        "terlebih dahulu untuk melatih model."
    )
    st.stop()

try:
    model = muat_model(str(MODEL_PATH))
except Exception as e:  # file rusak / tidak kompatibel
    st.error(f"Model gagal dimuat: **{type(e).__name__}**: {e}")
    st.info(
        "Biasanya hal ini terjadi karena versi perpustakaan tidak cocok. "
        "Cobalah membuat ulang model dengan `python train_model.py`."
    )
    st.stop()

metadata = muat_metadata(str(METADATA_PATH))

# --------------------------------------------------------------------------
# Tampilan utama
# --------------------------------------------------------------------------
st.title("🏠 Prediksi Harga Rumah California")
st.write(
    "Masukkan **6 atribut** karakteristik rumah untuk memperoleh estimasi "
    "median harga rumah pada blok tersebut (dataset *California Housing*)."
)

with st.sidebar:
    st.header("ℹ️ Tentang Model")
    st.markdown(
        """
- **Algoritma**: HistGradientBoostingRegressor
- **Dataset**: California Housing (20.640 blok sensus)
- **Target**: `MedHouseVal` (ratusan ribu USD)
- **Fitur**: MedInc, HouseAge, AveRooms, AveOccup, Latitude, Longitude
        """
    )

    if metadata:
        metrik = metadata.get("metrik", {})
        st.subheader("Metrik Evaluasi")
        st.metric("R² (data uji)", f"{metrik.get('r2_test', 0):.4f}")
        st.metric("RMSE", f"{metrik.get('rmse_test', 0):.4f}")
        st.metric("MAE", f"{metrik.get('mae_test', 0):.4f}")
        st.caption(
            f"CV R² 5-fold: {metrik.get('r2_cv_mean', 0):.4f} "
            f"± {metrik.get('r2_cv_std', 0):.4f}"
        )
        st.divider()
        st.caption("Versi library saat pelatihan:")
        st.json(metadata.get("versi_library", {}), expanded=False)

# --------------------------------------------------------------------------
# Form input pengguna
# --------------------------------------------------------------------------
with st.form("form_prediksi"):
    st.subheader("Input Atribut Rumah")

    kolom1, kolom2 = st.columns(2)

    nilai: dict[str, float] = {}
    for i, fitur in enumerate(FITUR):
        bawah, atas, bawaan, label = RENTANG[fitur]
        target_kolom = kolom1 if i % 2 == 0 else kolom2
        with target_kolom:
            nilai[fitur] = st.number_input(
                f"{fitur} — {label}",
                min_value=float(bawah),
                max_value=float(atas),
                value=float(bawaan),
                step=0.01,
                format="%.2f",
                key=f"in_{fitur}",
                help=f"Rentang data: {bawah:,.2f} – {atas:,.2f}",
            )

    kirim = st.form_submit_button("🔍 Prediksi Harga", type="primary")

# --------------------------------------------------------------------------
# Prediksi
# --------------------------------------------------------------------------
if kirim:
    pesan_error = validasi(nilai)

    if pesan_error:
        st.error("Input tidak valid:")
        for p in pesan_error:
            st.warning(f"- {p}")
    else:
        peringatan = luar_rentang_wajar(nilai)
        if peringatan:
            st.warning(
                "Atribut berikut berada di luar sebaran wajar data latih "
                f"({', '.join(peringatan)}). Prediksi mungkin kurang akurat."
            )

        # --- Inferensi dalam penanganan error ---
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: **{type(e).__name__}**: {e}")
        else:
            # MedHouseVal dibatasi pada 5.00001 (0.15–5.0) di dataset asli.
            hasil = min(max(hasil, 0.0), 5.0)

            st.success("Prediksi berhasil dilakukan.")

            kol_hasil, kol_ket = st.columns([1, 1])
            with kol_hasil:
                st.metric(
                    "Estimasi Median Harga Rumah",
                    f"${hasil * 100_000:,.0f}",
                    help="Satuan asli model MedHouseVal (ratusan ribu USD).",
                )
            with kol_ket:
                st.metric("Nilai MedHouseVal (mentah)", f"{hasil:.2f}")

            if hasil >= 5.0:
                st.caption(
                    "⚠️ Nilai mencapai batas atas dataset (5,0 ≈ $500.000); "
                    "harga sebenarnya bisa lebih tinggi."
                )

            # --- Visualisasi ---
            st.subheader("Visualisasi")
            grafik = pd.DataFrame(
                {"Nilai": [nilai[f] for f in ["MedInc", "HouseAge", "AveRooms", "AveOccup"]]},
                index=["MedInc", "HouseAge", "AveRooms", "AveOccup"],
            )
            kiri, kanan = st.columns(2)
            with kiri:
                st.caption("Atribut masukan (skala asli)")
                st.bar_chart(grafik)
            with kanan:
                st.caption("Posisi geografis terhadap harga prediksi")
                st.map(
                    pd.DataFrame(
                        {"lat": [nilai["Latitude"]], "lon": [nilai["Longitude"]]}
                    ),
                    zoom=5,
                )

            with st.expander("Lihat data yang dimodelkan"):
                st.dataframe(
                    pd.DataFrame([nilai], columns=FITUR),
                    width="stretch",
                    hide_index=True,
                )
