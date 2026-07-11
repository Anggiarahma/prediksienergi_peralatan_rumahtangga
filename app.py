import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Smart Energy Prediction",
    page_icon="⚡",
    layout="wide"
)


st.markdown("""
<style>
    /* 1. Animasi Latar Belakang */
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .stApp {
        background: linear-gradient(-45deg, #f1f5f9 0%, #e2e8f0 100%);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
    }
    
    /* 2. Glassmorphism Card Style */
    .custom-card {
        background: rgba(255, 255, 255, 0.85);
        -webkit-backdrop-filter: blur(10px);
        backdrop-filter: blur(10px);
        padding: 35px;
        border-radius: 25px;
        border: 1px solid rgba(255, 255, 255, 0.6);
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.05);
        margin-bottom: 35px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .custom-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.08);
    }
    
    /* 3. Header Styling */
    .main-title {
        text-align: center;
        background: linear-gradient(135deg, #1fa2ff 0%, #12d8fa 50%, #29ffc6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3.2em;
        margin-bottom: 5px;
    }
    
    .sub-title {
        text-align: center;
        color: #4b5563;
        font-size: 1.2em;
        margin-bottom: 25px;
    }

    /* 4. CUSTOM FORM INPUT (Menyelesaikan masalah Form Tidak Kelihatan & Kekecilan) */
    /* Menargetkan semua input box (Number, Date, dll) */
    div[data-testid="stMarkdownContainer"] p {
        font-size: 15px !important;
    }
    
    .stNumberInput input, .stDateInput input {
        background-color: #ffffff !important; /* Memaksa warna background form putih bersih */
        color: #1e293b !important; /* Warna teks di dalam form hitam/gelap tegas */
        font-size: 16px !important; /* Memperbesar ukuran teks input */
        font-weight: 600 !important;
        border: 2px solid #cbd5e1 !important; /* Border luar lebih jelas */
        border-radius: 10px !important;
        padding: 10px 14px !important; /* Membuat form tampak lebih tebal/besar */
        height: auto !important;
    }

    /* Efek focus saat form input diklik */
    .stNumberInput input:focus, .stDateInput input:focus {
        border-color: #1fa2ff !important;
        box-shadow: 0 0 0 3px rgba(31, 162, 255, 0.2) !important;
    }

    /* Memperbesar label teks di atas form */
    label[data-testid="stWidgetLabel"] {
        font-size: 15px !important;
        font-weight: 600 !important;
        color: #1e293b !important;
        margin-bottom: 6px !important;
    }

    /* 5. Modifikasi Desain Button */
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #1fa2ff 0%, #12d8fa 100%);
        color: white;
        font-size: 19px;
        font-weight: 700;
        border-radius: 18px;
        padding: 18px 25px;
        border: none;
        box-shadow: 0 10px 20px rgba(31, 162, 255, 0.2);
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        background: linear-gradient(135deg, #0f90e6 0%, #0db9e0 100%);
        transform: scale(1.01);
        box-shadow: 0 15px 30px rgba(31, 162, 255, 0.3);
    }

    /* 6. Metric Container */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.9);
        padding: 25px 30px;
        border-radius: 20px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.03);
        border: 1px solid rgba(255, 255, 255, 0.5);
    }
    
    h3, .stTabs [data-baseweb="tab"], .stExpander header div {
        color: #1e293b !important;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# ==========================
# LOAD DATA & MODEL
# ==========================
@st.cache_resource
def load_assets():
    model = joblib.load("random_forest_model.pkl")
    scaler = joblib.load("scaler.pkl")
    dataset = pd.read_csv("KAG_energydata_complete.csv")
    return model, scaler, dataset

model, scaler, dataset = load_assets()

# ==========================
# HEADER SECTION
# ==========================
st.markdown("""
<div class="custom-card">
    <h1 class="main-title">⚡ Smart Energy Prediction</h1>
    <p class="sub-title">Sistem Cerdas & Interaktif Prediksi Konsumsi Energi Rumah Tangga menggunakan <b>Random Forest Regression</b></p>
</div>
""", unsafe_allow_html=True)

# ==========================
# SIDEBAR CONTROL PANEL
# ==========================
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    st.write("Silakan pilih baris sampel data dari dataset di bawah ini:")
    
    baris = st.slider(
        "📂 Pilih Baris Dataset",
        min_value=0,
        max_value=len(dataset) - 1,
        value=0,
        format="Row %d"
    )
    
    st.divider()
    
    st.markdown("### 📋 Informasi Model")
    st.info("""
    - **Dataset:** KAG Energy Dataset
    - **Algoritma:** Random Forest Regressor
    - **Target:** Appliances Energy Consumption
    """)

# Mengambil baris data terpilih
row = dataset.iloc[baris]
tanggal = pd.to_datetime(row["date"])

# ==========================
# INPUT PARAMETER SECTION
# ==========================
st.markdown("### 📝 Sensor Input Parameter")

# Membagi kategori input menjadi Tabs
tab1, tab2, tab3 = st.tabs(["🏠 Indoor Sensors", "🌤 Outdoor Sensors", "📅 Waktu & Lingkungan Umum"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🛋️ Aktivitas Utama & Zona Atas**")
        lights = st.number_input("💡 Lights (Lampu)", value=float(row["lights"]))
        T1 = st.number_input("🌡️ T1 (Suhu Dapur)", value=float(row["T1"]))
        RH_1 = st.number_input("💧 RH_1 (Kelembaban Dapur)", value=float(row["RH_1"]))
        T2 = st.number_input("🌡️ T2 (Suhu Ruang Tamu)", value=float(row["T2"]))
        RH_2 = st.number_input("💧 RH_2 (Kelembaban Ruang Tamu)", value=float(row["RH_2"]))
        T3 = st.number_input("🌡️ T3 (Suhu Laundry)", value=float(row["T3"]))
        RH_3 = st.number_input("💧 RH_3 (Kelembaban Laundry)", value=float(row["RH_3"]))
    
    with col2:
        st.markdown("**🛌 Zona Kamar & Area Istirahat**")
        T4 = st.number_input("🌡️ T4 (Suhu Kamar Kantor)", value=float(row["T4"]))
        RH_4 = st.number_input("💧 RH_4 (Kelembaban Kamar Kantor)", value=float(row["RH_4"]))
        T5 = st.number_input("🌡️ T5 (Suhu Kamar Mandi)", value=float(row["T5"]))
        RH_5 = st.number_input("💧 RH_5 (Kelembaban Kamar Mandi)", value=float(row["RH_5"]))

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🧱 Sensor Eksterior Bangunan**")
        T6 = st.number_input("🌡️ T6 (Suhu Luar Bangunan)", value=float(row["T6"]))
        RH_6 = st.number_input("💧 RH_6 (Kelembaban Luar Bangunan)", value=float(row["RH_6"]))
        T7 = st.number_input("🌡️ T7 (Suhu Ruang Setrika)", value=float(row["T7"]))
        RH_7 = st.number_input("💧 RH_7 (Kelembaban Ruang Setrika)", value=float(row["RH_7"]))
    
    with col2:
        st.markdown("**🌳 Sensor Area Belakang**")
        T8 = st.number_input("🌡️ T8 (Suhu Kamar Anak)", value=float(row["T8"]))
        RH_8 = st.number_input("💧 RH_8 (Kelembaban Kamar Anak)", value=float(row["RH_8"]))
        T9 = st.number_input("🌡️ T9 (Suhu Kamar Orang Tua)", value=float(row["T9"]))
        RH_9 = st.number_input("💧 RH_9 (Kelembaban Kamar Orang Tua)", value=float(row["RH_9"]))

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**⏳ Konteks Waktu**")
        tanggal_input = st.date_input("📅 Tanggal", value=tanggal.date())
        hour = st.slider("🕒 Jam", 0, 23, int(tanggal.hour))
        st.markdown("<br>", unsafe_allow_html=True)
        T_out = st.number_input("🌡️ Temperature Outside", value=float(row["T_out"]))
        RH_out = st.number_input("💧 Humidity Outside", value=float(row["RH_out"]))
    
    with col2:
        st.markdown("**🌍 Lingkungan & Atmosfer**")
        Press_mm_hg = st.number_input("🌪️ Pressure", value=float(row["Press_mm_hg"]))
        Windspeed = st.number_input("💨 Wind Speed", value=float(row["Windspeed"]))
        Visibility = st.number_input("👀 Visibility", value=float(row["Visibility"]))
        Tdewpoint = st.number_input("💧 Dew Point", value=float(row["Tdewpoint"]))
        
        with st.expander("Variabel Acak (Random Variables)"):
            rv1 = st.number_input("rv1", value=float(row["rv1"]))
            rv2 = st.number_input("rv2", value=float(row["rv2"]))

# ==========================
# PREDICTION LOGIC
# ==========================
st.markdown("<br><br>", unsafe_allow_html=True)
predict_btn = st.button("🤖 PREDIKSI KONSUMSI ENERGI")

if predict_btn:
    month = tanggal_input.month
    day = tanggal_input.day
    weekday = tanggal_input.weekday()

    input_data = pd.DataFrame({
        "lights": [lights], "T1": [T1], "RH_1": [RH_1], "T2": [T2], "RH_2": [RH_2],
        "T3": [T3], "RH_3": [RH_3], "T4": [T4], "RH_4": [RH_4], "T5": [T5],
        "RH_5": [RH_5], "T6": [T6], "RH_6": [RH_6], "T7": [T7], "RH_7": [RH_7],
        "T8": [T8], "RH_8": [RH_8], "T9": [T9], "RH_9": [RH_9], "T_out": [T_out],
        "Press_mm_hg": [Press_mm_hg], "RH_out": [RH_out], "Windspeed": [Windspeed],
        "Visibility": [Visibility], "Tdewpoint": [Tdewpoint], "rv1": [rv1], "rv2": [rv2],
        "month": [month], "day": [day], "hour": [hour], "weekday": [weekday]
    })

    input_scaled = scaler.transform(input_data)

    hasil = model.predict(input_scaled)[0]

    st.markdown("### 📊 Hasil Analisis Prediksi")
    
    c1, c2, c3 = st.columns(3)
    c1.metric("⚡ Prediksi Energi", f"{hasil:.2f} Wh")
    c2.metric("🏠 Nilai Aktual", f"{row['Appliances']} Wh")
    
    selisih = row['Appliances'] - hasil
    c3.metric("📉 Selisih (Aktual - Prediksi)", f"{abs(selisih):.2f} Wh", delta=f"{selisih:.2f} Wh", delta_color="inverse")

    st.markdown("**Status Konsumsi:**")
    if hasil < 50:
        st.success("🟢 **Konsumsi Energi Rendah** — Penggunaan energi rumah tangga berjalan sangat efisien.")
    elif hasil < 150:
        st.warning("🟡 **Konsumsi Energi Sedang** — Penggunaan energi dalam batas normal/wajar.")
    else:
        st.error("🔴 **Konsumsi Energi Tinggi** — Terdeteksi lonjakan penggunaan energi yang signifikan!")

# ==========================
# FOOTER
# ==========================
st.divider()
st.caption("⚡ Smart Energy Prediction System | Powered by Streamlit, Random Forest, & Interactive Custom Form UI")