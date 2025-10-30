import streamlit as st
import numpy as np
import librosa
import joblib
import matplotlib.pyplot as plt
import librosa.display
from pathlib import Path

# -------------------- App Configuration --------------------
st.set_page_config(
    page_title="🎶 Music Genre Classifier (Random Forest)",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/rf_genre_classifier.joblib"
SR = 22050
N_MFCC = 20


# -------------------- Dark Theme Styling --------------------
st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: #E0E0E0;
        font-family: "Segoe UI", sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #0E1117;
    }

    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    h1, h3 {
        color: #00B4D8;
    }

    .stButton>button {
        background-color: #00B4D8;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5em 1em;
        font-weight: bold;
        transition: 0.3s ease;
    }

    .stButton>button:hover {
        background-color: #0077B6;
        transform: scale(1.02);
    }

    .stFileUploader label {
        background-color: #1E293B;
        border-radius: 8px;
        padding: 0.6em;
    }

    .footer {
        text-align: center;
        font-size: 15px;
        margin-top: 40px;
        color: #A3A3A3;
    }
    </style>
""", unsafe_allow_html=True)


# -------------------- Load Model --------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


# -------------------- Header --------------------
st.markdown("<h1 style='text-align:center;'>🎵 Music Genre Classifier (Random Forest)</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:17px;'>Upload a <b>.wav</b> file to predict its genre using MFCC features 🎧</p>", unsafe_allow_html=True)
st.markdown("---")


# -------------------- File Upload --------------------
uploaded_file = st.file_uploader("🎼 Choose an audio file", type=["wav"])

if uploaded_file:
    # Play audio
    st.audio(uploaded_file, format='audio/wav')

    # -------------------- Feature Extraction --------------------
    with st.spinner("Extracting features..."):
        y_audio, sr = librosa.load(uploaded_file, sr=SR, duration=30)
        mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=N_MFCC)
        mfcc_scaled = np.mean(mfcc.T, axis=0).reshape(1, -1)

    st.success("Features extracted successfully!")

    # -------------------- Prediction --------------------
    with st.spinner("Predicting music genre..."):
        prediction = model.predict(mfcc_scaled)[0]

    st.markdown(
        f"<h3 style='text-align:center; color:#00B4D8;'>🎶 Predicted Genre: <b>{prediction}</b></h3>",
        unsafe_allow_html=True
    )

    # -------------------- Visualization --------------------
    st.markdown("### 🎵 Audio Visualizations")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Waveform**")
        fig1, ax1 = plt.subplots(figsize=(8, 3))
        librosa.display.waveshow(y_audio, sr=sr, ax=ax1, color="#00B4D8")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Amplitude")
        ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col2:
        st.markdown("**MFCC Features**")
        fig2, ax2 = plt.subplots(figsize=(8, 3))
        img = librosa.display.specshow(mfcc, x_axis='time', ax=ax2, cmap='magma')
        plt.colorbar(img, ax=ax2, format="%+2.f")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("MFCC Coefficients")
        st.pyplot(fig2)

    # -------------------- Sidebar --------------------
    st.sidebar.header("📊 Audio Information")
    st.sidebar.write(f"🎚 **Sampling Rate:** {sr} Hz")
    st.sidebar.write(f"🎵 **MFCC Count:** {N_MFCC}")
    st.sidebar.write(f"⏱ **Duration:** {librosa.get_duration(y=y_audio, sr=sr):.2f} sec")
    st.sidebar.write(f"🎶 **Predicted Genre:** {prediction}")

else:
    st.info("👆 Upload a `.wav` audio file to start classification.")

# -------------------- Footer --------------------
st.markdown(
    "<div class='footer'>Made with ❤️ using Streamlit | Developed by <b>Prakhar Garg</b></div>",
    unsafe_allow_html=True
)
