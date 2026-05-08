import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ============================================================
# PERBAIKAN 1: Cache pipeline agar tidak di-load ulang setiap
# kali tombol ditekan (hemat waktu & memori)
# ============================================================
@st.cache_resource
def load_pipeline():
    return FraudInferencePipeline()


class FraudInferencePipeline:
    # PERBAIKAN 2: Threshold disesuaikan dengan notebook (0.3)
    THRESHOLD = 0.3

    def __init__(self):
        try:
            self.xgb_model = joblib.load('fraud_model_xgboost.pkl')
            self.iso_model  = joblib.load('iso_forest_model.pkl')
            self.encoders   = joblib.load('label_encoders.pkl')
            self.state      = joblib.load('state_mapping.pkl')
            self.cat_cols   = joblib.load('cat_cols.pkl')
            self.num_cols   = joblib.load('num_cols.pkl')
        except FileNotFoundError as e:
            # PERBAIKAN 3: Error handling — pesan jelas ke user
            raise FileNotFoundError(
                f"File model tidak ditemukan: {e}\n"
                "Pastikan semua file .pkl berada di direktori yang sama dengan app.py"
            )

    def preprocess(self, raw_data: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw_data])

        # Reindex agar memiliki semua kolom yang diharapkan model
        base_features = [c for c in list(self.cat_cols) + list(self.num_cols) if c != 'isFraud']
        df = df.reindex(columns=base_features)

        # Imputasi
        cols_cat = [c for c in self.cat_cols if c in df.columns]
        cols_num = [c for c in self.num_cols if c in df.columns]
        df[cols_cat] = df[cols_cat].fillna('MISSING')
        df[cols_num] = df[cols_num].fillna(-999)

        # Label Encoding
        for col in cols_cat:
            le = self.encoders[col]
            df[col] = df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )

        # Anomaly Score
        features_for_iso = df[self.iso_model.feature_names_in_]
        anomaly_score = self.iso_model.predict(features_for_iso)

        # Feature Engineering — dikumpulkan dulu, concat sekaligus
        transaction_hour = (df['TransactionDT'] / 3600) % 24

        count_cols = {
            f'{col}_count': df[col].map(self.state['counts'].get(col, {})).fillna(0)
            for col in ['card1', 'card2', 'card3', 'card5', 'addr1', 'P_emaildomain']
        }

        card1_map = self.state['means'].get('card1_mean', {})
        amt_to_mean_card1 = df['TransactionAmt'] / df['card1'].map(card1_map).fillna(1)

        trans_count_per_hour = df.apply(
            lambda x: self.state['hourly'].get(
                (x['card1'], (x['TransactionDT'] / 3600) % 24), 0
            ),
            axis=1
        )

        new_cols = pd.DataFrame(
            {
                'anomaly_score'      : anomaly_score,
                'Transaction_hour'   : transaction_hour,
                **count_cols,
                'Amt_to_mean_card1'  : amt_to_mean_card1,
                'trans_count_per_hour': trans_count_per_hour,
            },
            index=df.index
        )
        df = pd.concat([df, new_cols], axis=1)

        # Pastikan urutan kolom sesuai ekspektasi XGBoost
        df = df[self.xgb_model.feature_names_in_]
        return df

    def predict(self, raw_data: dict) -> dict:
        processed_df = self.preprocess(raw_data)
        prob = self.xgb_model.predict_proba(processed_df)[:, 1][0]
        is_fraud = prob >= self.THRESHOLD

        # PERBAIKAN 4: Return info lebih lengkap untuk UI
        if prob >= 0.7:
            risk_level = "VERY HIGH"
            color = "🔴"
        elif prob >= 0.3:
            risk_level = "HIGH"
            color = "🟠"
        elif prob >= 0.1:
            risk_level = "MEDIUM"
            color = "🟡"
        else:
            risk_level = "LOW"
            color = "🟢"

        return {
            "is_fraud"  : bool(is_fraud),
            "confidence": round(float(prob), 4),
            "risk_level": risk_level,
            "color"     : color,
        }


# ============================================================
# UI Streamlit
# ============================================================
st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Digital Payment Fraud Detection")
st.caption("Masukkan detail transaksi untuk memeriksa risiko fraud.")

# PERBAIKAN 5: Load pipeline sekali, tampilkan error jika gagal
try:
    pipeline = load_pipeline()
    st.success("✅ Model berhasil dimuat.", icon="✅")
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.divider()

# ============================================================
# Form Input
# PERBAIKAN 6: Field diperluas — tambah card2, card3, card5
# agar prediksi lebih akurat (tidak semua pakai nilai default)
# ============================================================
with st.form("transaction_form"):
    st.subheader("Detail Transaksi")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Info Transaksi**")
        tx_id  = st.number_input("Transaction ID",          value=3000000)
        tx_amt = st.number_input("Transaction Amount ($)",  value=50.0, min_value=0.0)
        tx_dt  = st.number_input("Transaction DT (detik)",  value=86400, min_value=0)

    with col2:
        st.markdown("**Info Kartu**")
        card1 = st.number_input("Card 1", value=13926)
        card2 = st.number_input("Card 2", value=117.0)
        card3 = st.number_input("Card 3", value=150.0)
        card5 = st.number_input("Card 5", value=226.0)

    with col3:
        st.markdown("**Info Lokasi & Email**")
        addr1   = st.number_input("Address 1",      value=315.0)
        p_email = st.text_input("P_emaildomain",    value="gmail.com")
        r_email = st.text_input("R_emaildomain",    value="gmail.com")

    submitted = st.form_submit_button("🔍 Periksa Transaksi", use_container_width=True)

# ============================================================
# Prediksi & Tampilan Hasil
# ============================================================
if submitted:
    data = {
        "TransactionID" : tx_id,
        "TransactionAmt": tx_amt,
        "TransactionDT" : tx_dt,
        "card1"         : card1,
        "card2"         : card2,
        "card3"         : card3,
        "card5"         : card5,
        "addr1"         : addr1,
        "P_emaildomain" : p_email,
        "R_emaildomain" : r_email,
    }

    with st.spinner("Menganalisis transaksi..."):
        try:
            result = pipeline.predict(data)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
            st.stop()

    st.divider()
    st.subheader("Hasil Analisis")

    m1, m2, m3 = st.columns(3)
    m1.metric("Risk Level",   f"{result['color']} {result['risk_level']}")
    m2.metric("Fraud Score",  f"{result['confidence']:.4f}")
    m3.metric("Threshold",    f"{FraudInferencePipeline.THRESHOLD}")

    st.progress(float(result['confidence']), text=f"Fraud Probability: {result['confidence']*100:.1f}%")

    if result["is_fraud"]:
        st.error(
            f"🚨 **TRANSAKSI BERISIKO TINGGI**\n\n"
            f"Skor fraud **{result['confidence']}** melewati threshold **{FraudInferencePipeline.THRESHOLD}**. "
            f"Disarankan untuk melakukan verifikasi manual.",
            icon="🚨"
        )
    else:
        st.success(
            f"✅ **TRANSAKSI AMAN**\n\n"
            f"Skor fraud **{result['confidence']}** di bawah threshold **{FraudInferencePipeline.THRESHOLD}**.",
            icon="✅"
        )