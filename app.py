import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import time
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="NIDS — ML Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background-color: #1E2127;
        border-radius: 10px;
        padding: 18px;
        text-align: center;
        border-left: 5px solid #4CAF50;
        margin-bottom: 10px;
    }
    .metric-attack { border-left: 5px solid #F44336; }
    .metric-warn   { border-left: 5px solid #FF9800; }
    .big-font { font-size: 28px !important; font-weight: bold; }
    .sub-label { font-size: 13px; color: #aaa; }
    .section-title { font-size: 20px; font-weight: 600; margin: 16px 0 8px 0; }
</style>
""", unsafe_allow_html=True)


# ─── Model yükleme ────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        rf    = joblib.load('rf_model.pkl')
        scaler = joblib.load('scaler.pkl')
        cols  = joblib.load('numeric_cols.pkl')
        cls   = joblib.load('classes.pkl')
        mlp   = joblib.load('mlp_model.pkl') if __import__('os').path.exists('mlp_model.pkl') else None
        return rf, mlp, scaler, cols, cls
    except FileNotFoundError:
        return None, None, None, None, None

@st.cache_data
def load_metrics():
    try:
        with open('metrics.json') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


rf_model, mlp_model, scaler, numeric_cols, classes = load_models()
metrics = load_metrics()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛡️ NIDS Kontrol")
    st.markdown("---")
    page = st.radio("Sayfa Seçin", [
        "🔍 Canlı Analiz",
        "🌲 Feature Importance",
    ])
    st.markdown("---")
    if rf_model:
        st.success("RF Modeli: Yüklendi")
    else:
        st.error("RF Modeli: Bulunamadı")
    if mlp_model:
        st.success("MLP Modeli: Yüklendi")
    else:
        st.warning("MLP Modeli: Yüklenmedi")
    if metrics:
        st.success("Metrikler: Yüklendi")
    else:
        st.warning("metrics.json: Yok — train.py çalıştırın")

st.title("🛡️ ML-Based Network Intrusion Detection System")
st.caption("CICIDS2017 | Random Forest + MLP | Phase 2 — Istanbul Commerce University")
st.markdown("---")

if rf_model is None:
    st.error("Modeller bulunamadı. Lütfen önce `train.py` çalıştırın.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════
# SAYFA 1 — CANLI ANALİZ (Manuel Giriş)
# ═══════════════════════════════════════════════════════════════════
if page == "🔍 Canlı Analiz":
    st.subheader("Manuel Ağ Paketi Oluştur & Analiz Et")
    st.info("Senaryo seç veya değerleri kendin gir — model kullandığı tüm özellikleri eksiksiz görür.")

    # Gerçek dataset satırlarından alınan değerler
    SCENARIOS = {
        "— Boş (manuel giriş) —": {},
        "🟢 Normal HTTP Trafiği": {
            "Destination Port": 80.0,
            "Flow Duration": 115550790.0,
            "Flow Bytes/s": 334.9,
            "Flow Packets/s": 0.55,
            "Total Fwd Packets": 31.0,
            "Flow IAT Mean": 1834139.0,
            "Fwd Packet Length Max": 318.0,
            "Init_Win_bytes_backward": 939.0,
        },
        "🔴 DDoS Saldırısı": {
            "Destination Port": 80.0,
            "Flow Duration": 71548585.0,
            "Flow Bytes/s": 162.9,
            "Flow Packets/s": 0.18,
            "Total Fwd Packets": 8.0,
            "Flow IAT Mean": 5962382.0,
            "Fwd Packet Length Max": 20.0,
            "Init_Win_bytes_backward": 229.0,
        },
        "🟠 Port Tarama (PortScan)": {
            "Destination Port": 54045.0,
            "Flow Duration": 41.0,
            "Flow Bytes/s": 195121.9,
            "Flow Packets/s": 48780.5,
            "Total Fwd Packets": 1.0,
            "Flow IAT Mean": 41.0,
            "Fwd Packet Length Max": 2.0,
            "Init_Win_bytes_backward": 0.0,
        },
        "🟡 FTP Brute Force": {
            "Destination Port": 21.0,
            "Flow Duration": 3.0,
            "Flow Bytes/s": 4666666.7,
            "Flow Packets/s": 666666.7,
            "Total Fwd Packets": 2.0,
            "Flow IAT Mean": 3.0,
            "Fwd Packet Length Max": 14.0,
            "Init_Win_bytes_backward": -1.0,
        },
        "🔵 SSH Brute Force": {
            "Destination Port": 22.0,
            "Flow Duration": 77.0,
            "Flow Bytes/s": 0.0,
            "Flow Packets/s": 25974.0,
            "Total Fwd Packets": 1.0,
            "Flow IAT Mean": 77.0,
            "Fwd Packet Length Max": 0.0,
            "Init_Win_bytes_backward": 247.0,
        },
    }

    scenario = st.selectbox("Hazır Senaryo Şablonu Seç", list(SCENARIOS.keys()))
    preset = SCENARIOS[scenario]

    def pv(key, default):
        return float(preset.get(key, default))

    st.markdown("---")
    st.markdown("### Özellik Değerlerini Gir")
    st.caption(f"Model {len(numeric_cols)} özellik kullanıyor — tümü gösteriliyor, eksik kalmıyor.")

    # Tüm özellikleri 4'lü grid içinde dinamik olarak göster
    FIELD_HELP = {
        "Destination Port":        "Hedef port (80=HTTP, 443=HTTPS, 22=SSH, 21=FTP, 445=SMB)",
        "Flow Duration":           "Bağlantı süresi µs — DDoS'ta 1000'in altında",
        "Flow Bytes/s":            "Saniyedeki byte — DDoS'ta milyonlara çıkar",
        "Flow Packets/s":          "Saniyedeki paket sayısı — flood'da çok yüksek",
        "Total Fwd Packets":       "Toplam gönderilen paket sayısı",
        "Flow IAT Mean":           "Paketler arası ortalama süre µs — flood'da ~0",
        "Fwd Packet Length Max":   "Max paket boyutu — DDoS'ta küçük, normal'de büyük",
        "Init_Win_bytes_backward": "Sunucu TCP window — 0 veya -1 ise cevap gelmedi",
    }

    input_vals = {}
    defaults = {
        "Destination Port": 80.0,
        "Flow Duration": 115550790.0,
        "Flow Bytes/s": 334.9,
        "Flow Packets/s": 0.55,
        "Total Fwd Packets": 31.0,
        "Flow IAT Mean": 1834139.0,
        "Fwd Packet Length Max": 318.0,
        "Init_Win_bytes_backward": 939.0,
    }

    cols_ui = st.columns(4)
    for i, feat in enumerate(numeric_cols):
        default_val = pv(feat, defaults.get(feat, 0.0))
        help_txt = FIELD_HELP.get(feat, "")
        input_vals[feat] = cols_ui[i % 4].number_input(
            feat, value=default_val, min_value=-1.0, help=help_txt,
            key=f"{scenario}__{feat}"
        )

    st.markdown("---")
    model_choice = st.radio("Model Seçin", ["Random Forest", "MLP"] if mlp_model else ["Random Forest"], horizontal=True)

    if st.button("🔍 Analiz Et", use_container_width=True, type="primary"):
        X_input = pd.DataFrame([input_vals])[numeric_cols]
        X_scaled = scaler.transform(X_input)

        model = rf_model if model_choice == "Random Forest" else mlp_model
        pred_enc   = model.predict(X_scaled)[0]
        pred_label = classes[pred_enc]
        proba      = model.predict_proba(X_scaled)[0]
        confidence = float(np.max(proba))

        st.markdown("---")
        if pred_label == 'BENIGN':
            st.success(f"✅ GÜVENLİ TRAFİK — {pred_label}  |  Güven: %{confidence*100:.1f}")
        else:
            st.error(f"⚠️ SİBER SALDIRI TESPİT EDİLDİ — **{pred_label}**  |  Güven: %{confidence*100:.1f}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Tahmin", pred_label)
        c2.metric("Güven", f"%{confidence*100:.2f}")
        c3.metric("Model", model_choice)

        prob_df = pd.DataFrame({"Sınıf": classes, "Olasılık": proba}).sort_values("Olasılık", ascending=True)
        fig_prob = px.bar(
            prob_df, x="Olasılık", y="Sınıf", orientation="h",
            title="Tüm Sınıflar için Tahmin Olasılıkları",
            color="Olasılık", color_continuous_scale="RdYlGn",
            template="plotly_dark", height=420
        )
        fig_prob.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_prob, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# SAYFA 2 — FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════
elif page == "🌲 Feature Importance":
    st.subheader("Top-20 Feature Importance — Random Forest")

    if not metrics or 'feature_importance' not in metrics.get('random_forest', {}):
        st.warning("Feature importance verisi yok. train.py'yi çalıştırın.")
        st.stop()

    fi = metrics['random_forest']['feature_importance']
    fi_df = pd.DataFrame(list(fi.items()), columns=['Özellik', 'Importance'])
    fi_df = fi_df.sort_values('Importance', ascending=True)

    fig_fi = px.bar(fi_df, x='Importance', y='Özellik', orientation='h',
                    title="Top-20 Feature Importance (Mean Decrease in Impurity)",
                    color='Importance', color_continuous_scale='Greens',
                    template='plotly_dark', height=600)
    fig_fi.update_layout(showlegend=False, yaxis=dict(tickfont=dict(size=11)))
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("### Özellik Açıklamaları")
    explanations = {
        'Destination Port': 'Hedef port — hangi servise saldırıldığını gösterir',
        'Flow Duration': 'Akış süresi — kısa/uzun süreli saldırıları ayırt eder',
        'Total Fwd Packets': 'İletilen paket sayısı — trafik hacmini ölçer',
        'Flow IAT Mean': 'Paketler arası ortalama süre — DoS patikasını gösterir',
        'Bwd Packet Length Max': 'Geri yönde max paket boyutu — yanıt büyüklüğü',
    }
    top5 = fi_df.tail(5)['Özellik'].tolist()
    for feat in reversed(top5):
        desc = explanations.get(feat, "CICIDS2017 akış istatistiği")
        st.markdown(f"- **{feat}**: {desc}")
