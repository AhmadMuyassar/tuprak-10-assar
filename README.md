# tuprak-10-assar
# Aplikasi Prediksi Estimated Salary (`Churn_Modelling.csv`)

Aplikasi web berbasis **Streamlit** untuk memprediksi nilai kontinu `EstimatedSalary` nasabah berdasarkan **5 atribut** (`CreditScore`, `Age`, `Tenure`, `Balance`, dan `Geography`) menggunakan *pipeline* regresi yang dilatih pada dataset `Churn_Modelling.csv` (10.000 baris).

## Keterangan Model
- **Dataset**: `Churn_Modelling.csv` (split 80:20, `random_state=42`)
- **Fitur Input (5 atribut)**: `CreditScore` (numerik), `Age` (numerik), `Tenure` (numerik), `Balance` (numerik), dan `Geography` (kategorikal)
- **Target Regresi**: `EstimatedSalary`
- **Pipeline Preprocessing & Model**: `ColumnTransformer` (`StandardScaler` untuk fitur numerik dan `OneHotEncoder` untuk `Geography`) + `Ridge(alpha=1.0)`
- **Metrik Evaluasi Data Uji**: MAE = `49,839.48`, RMSE = `57,554.44`, R² = `-0.0034`

## Cara Menjalankan Secara Lokal
1. Masuk ke folder proyek di terminal:
   ```bash
   cd tugas-regresi-modul10
