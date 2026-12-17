import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Estimated Salary",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = "model_churn_regresi_5fitur_pipeline.pkl"
FITUR_URUT = ["CreditScore", "Age", "Tenure", "Balance", "Geography"]
RENTANG_LATIH = {
    "CreditScore": (350, 850),
    "Age": (18, 92),
    "Tenure": (0, 10),
    "Balance": (0.0, 250898.09),
}


@st.cache_resource
def muat_model(path):
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.title("📊 Prediksi Estimated Salary Nasabah")
st.markdown(
    "Aplikasi ini memprediksi nilai **EstimatedSalary** nasabah berdasarkan **5 atribut** "
    "dari dataset `Churn_Modelling.csv`. Di halaman ini kamu bisa mengisi data nasabah, "
    "melihat hasil prediksi dan grafik perbandingan nilai, serta memeriksa ringkasan model."
)

with st.expander("ℹ️ Informasi Model & Metrik Evaluasi"):
    st.markdown(
        "- **Dataset**: `Churn_Modelling.csv` (10.000 baris, split 80:20, `random_state=42`)\n"
        "- **5 Fitur**: `CreditScore`, `Age`, `Tenure`, `Balance`, `Geography`\n"
        "- **Pipeline**: `StandardScaler` + `OneHotEncoder` + `Ridge(alpha=1.0)`\n"
        "- **Evaluasi Test Set**: MAE = `49,839.48` | RMSE = `57,554.44` | R² = `-0.0034`"
    )

st.divider()
kol_kiri, kol_kanan = st.columns([1.1, 1], gap="large")

with kol_kiri:
    st.subheader("1. Input 5 Atribut Nasabah")
    credit_score = st.number_input("CreditScore", min_value=300, max_value=900, value=650, step=1)
    age = st.number_input("Age", min_value=17, max_value=100, value=38, step=1)
    tenure = st.number_input("Tenure (tahun)", min_value=0, max_value=15, value=5, step=1)
    balance = st.number_input("Balance", min_value=0.0, max_value=300000.0, value=75000.0, step=100.0)
    geography = st.selectbox("Geography", options=["France", "Germany", "Spain"])
    proses = st.button("Prediksi Estimated Salary", type="primary", use_container_width=True)

with kol_kanan:
    st.subheader("2. Hasil Prediksi & Visualisasi")
    if not proses:
        st.info("Atur 5 nilai fitur di sebelah kiri lalu klik **Prediksi Estimated Salary**.")
    else:
        if credit_score <= 0 or age < 17:
            st.error("Input tidak valid: pastikan CreditScore > 0 dan Age minimal 17.")
            st.stop()

        luar_rentang = [
            nama
            for nama, val in [
                ("CreditScore", credit_score),
                ("Age", age),
                ("Tenure", tenure),
                ("Balance", balance),
            ]
            if not (RENTANG_LATIH[nama][0] <= val <= RENTANG_LATIH[nama][1])
        ]
        if luar_rentang:
            st.warning("Nilai di luar rentang data latih: " + ", ".join(luar_rentang) + ".")

        data_input = pd.DataFrame(
            [{
                "CreditScore": credit_score,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "Geography": geography,
            }],
            columns=FITUR_URUT,
        )

        try:
            prediksi = max(0.0, float(model.predict(data_input)[0]))
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
            st.stop()

        st.metric("Prediksi Estimated Salary", f"{prediksi:,.2f}")
        st.caption(f"Wilayah: {geography} | CreditScore: {credit_score} | Age: {age}")

        grafik_df = pd.DataFrame(
            {
                "Nilai": [
                    float(credit_score),
                    float(age) * 100,
                    float(tenure) * 1000,
                    float(balance),
                    prediksi,
                ]
            },
            index=["CreditScore", "Age (x100)", "Tenure (x1000)", "Balance", "Prediksi Salary"],
        )
        st.bar_chart(grafik_df, height=260)