# UAP-MACHINE-LEARNING

# Prediksi Tingkat Kepuasan Pelanggan pada Transaksi Ritel Global Berbasis Web Menggunakan Perbandingan Feedforward Neural Network dan XGBoost

Aplikasi web berbasis **Streamlit** untuk memprediksi tingkat kepuasan pelanggan (`Customer_Rating`, skala `1.0–5.0`) pada transaksi ritel global sekaligus membandingkan performa **Feedforward Neural Network (FNN)** dan **XGBoost**. Proyek ini disusun untuk memenuhi **Machine Learning Module Final Exam (Version 2.2, August 2026)** di Laboratorium Informatika Universitas Muhammadiyah Malang.

## 1. Deskripsi Project

Kepuasan pelanggan menjadi indikator penting dalam evaluasi operasional ritel global. Pada proyek ini, data transaksi tabular digunakan untuk memprediksi nilai `Customer_Rating` secara interaktif melalui web, dilengkapi perbandingan dua pendekatan pemodelan (neural network berbasis Keras/TensorFlow dan *gradient boosted trees* berbasis XGBoost), visualisasi evaluasi, serta interpretasi fitur (*Permutation Feature Importance*).

- **Dataset:** `cleaned_global_ecommerce_data.csv` (50.000 baris, 15 kolom; memenuhi kriteria *Tabular Data* minimal 50.000 data dan 12 kolom)
- **Target Prediksi:** `Customer_Rating` (rentang `1.0–5.0`)
- **Fitur Utama:** `Customer_Age`, `Gender`, `Location`, `Product_Category`, `Payment_Method`, `Unit_Price`, `Quantity`, `Discount_Applied`, `Total_Revenue` (dihitung otomatis), `Delivery_Time_Days`, serta fitur waktu (`Month`, `DayOfWeek` dari `Date`)

## 2. Installation Steps

1. **Masuk ke folder proyek & aktifkan virtual environment (Windows PowerShell):**
   ```powershell
   cd D:\rating-prediction-web
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependensi:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Pastikan dataset berada di `data/cleaned_global_ecommerce_data.csv`, lalu latih model:**
   ```powershell
   python train.py
   ```

4. **Jalankan aplikasi web Streamlit:**
   ```powershell
   streamlit run app.py
   ```

## 3. Deskripsi Model

- **Preprocessing (`ColumnTransformer`):**
  - Fitur numerik dinormalisasi menggunakan `StandardScaler`.
  - Fitur kategorikal di-encode menggunakan `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Feedforward Neural Network (FNN / Keras):**
  - Arsitektur *dense* dengan regularisasi L2, *Dropout*, *EarlyStopping*, dan lapisan keluaran `Dense(1, activation="sigmoid")` + `Rescaling(scale=4.0, offset=1.0)` agar prediksi terikat pada rentang `[1.0, 5.0]`.
- **XGBoost Regressor:**
  - Model *gradient boosting* berbasis pohon (`n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`).
- **Explainable AI (XAI):**
  - *Permutation Feature Importance* pada model XGBoost (`artifacts/xai_permutation_xgb.csv`) untuk melihat fitur yang paling memengaruhi RMSE.

## 4. Results and Analysis

Hasil evaluasi pada *test set* dari eksekusi `train.py` terakhir dirangkum pada tabel berikut[cite: 1, 6, 10]:

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| Feedforward_NN | 0.508145 | 0.594585 | 0.707648 |
| XGBoost | 0.510942 | 0.598062 | 0.704219 |

- Analisis perbandingan: `Feedforward_NN` mencatat error sedikit lebih rendah (`MAE` dan `RMSE`) serta `R²` sedikit lebih tinggi dibanding `XGBoost`, dengan selisih yang relatif tipis.
- Grafik & artefak evaluasi:
  - Tabel metrik: `artifacts/metrics_comparison.csv`
  - Scatter plot *Actual vs Predicted*: `artifacts/actual_vs_pred.png`
  - Grafik *feature importance* (XAI): tab **XAI & Insights** pada `app.py` (sumber `artifacts/xai_permutation_xgb.csv`)

## 5. Live Demo Link

- **GitHub Repository:** `https://github.com/ekal-17/UAP-MACHINE-LEARNING`
- **Live Demo (Streamlit Community Cloud):** `https://uap-machine-learningg.streamlit.app/`
  
## 6. Struktur Folder
```text
UAP MACHINE LEARNING/
├── README.md
├── requirements.txt
├── train.py
├── app.py
├── data/
│   └── cleaned_global_ecommerce_data.csv
└── artifacts/
    ├── preprocessor.joblib
    ├── xgboost_model.joblib
    ├── fnn_model.keras
    ├── metrics_comparison.csv
    ├── xai_permutation_xgb.csv
    ├── actual_vs_pred.png
    └── metadata.json
```
