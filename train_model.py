"""
Tugas Praktikum 10 - Regresi Harga Rumah California
====================================================
Melatih model regresi untuk memprediksi nilai median harga rumah
(MedHouseVal, dalam satuan ratusan ribu USD) dari dataset California Housing.

Keluaran:
    artifacts/model_housing.pkl   -> pipeline (preprocessing + model) hasil joblib
    artifacts/metadata.json       -> versi library, metrik evaluasi, daftar fitur

Jalankan:
    python train_model.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model_housing.pkl"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"

TARGET = "MedHouseVal"

# 6 atribut terpilih dari 8 atribut dataset (syarat tugas: minimal 5 atribut).
# AveBedrms dan Population tidak dipakai karena kontribusinya paling kecil.
FITUR = [
    "MedInc",     # median pendapatan rumah tangga (10 ribu USD)
    "HouseAge",   # median umur rumah (tahun)
    "AveRooms",   # rata-rata jumlah kamar per rumah
    "AveOccup",   # rata-rata jumlah penghuni per rumah
    "Latitude",   # lintang
    "Longitude",  # bujur
]


def buat_pipeline() -> Pipeline:
    """Menyusun pipeline: imputasi + scaling + model regresi.

    Seluruh preprocessing ikut diserialisasi bersama model sehingga
    input mentah dari pengguna bisa langsung dimasukkan ke pipeline.
    """
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numerik",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                FITUR,
            )
        ],
        remainder="drop",
    )

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.0,
        random_state=RANDOM_STATE,
    )

    return Pipeline(steps=[("preprocessing", preprocessing), ("model", model)])


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data
    print("Memuat dataset California Housing ...")
    dataset = fetch_california_housing(as_frame=True)
    data: pd.DataFrame = dataset.frame
    print(f"  bentuk data : {data.shape[0]} baris x {data.shape[1]} kolom")

    X = data[FITUR]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"  data latih  : {len(X_train)} baris")
    print(f"  data uji    : {len(X_test)} baris")

    # --------------------------------------------------------------- latih
    pipeline = buat_pipeline()
    print("\nMelatih model HistGradientBoostingRegressor ...")
    pipeline.fit(X_train, y_train)

    # ------------------------------------------------------------- evaluasi
    pred = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))

    cv = cross_val_score(
        buat_pipeline(),
        X_train,
        y_train,
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="r2",
        n_jobs=-1,
    )

    print("\nHasil evaluasi pada data uji:")
    print(f"  R2   = {r2:.4f}")
    print(f"  RMSE = {rmse:.4f}  (sekitar {rmse * 100:.1f} ribu USD)")
    print(f"  MAE  = {mae:.4f}  (sekitar {mae * 100:.1f} ribu USD)")
    print(f"  CV R2 (5-fold) = {cv.mean():.4f} +/- {cv.std():.4f}")

    # ------------------------------------------------------- simpan model
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    ukuran_kb = MODEL_PATH.stat().st_size / 1024
    print(f"\nModel disimpan ke : {MODEL_PATH} ({ukuran_kb:.0f} KB)")

    # ------------------------------------------------------------ metadata
    metadata = {
        "nama_model": "HistGradientBoostingRegressor",
        "target": TARGET,
        "satuan_target": "ratusan ribu USD",
        "fitur": FITUR,
        "jumlah_data": int(len(data)),
        "metrik": {
            "r2_test": round(r2, 4),
            "rmse_test": round(rmse, 4),
            "mae_test": round(mae, 4),
            "r2_cv_mean": round(float(cv.mean()), 4),
            "r2_cv_std": round(float(cv.std()), 4),
        },
        "versi_library": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Metadata disimpan ke : {METADATA_PATH}")


if __name__ == "__main__":
    main()
